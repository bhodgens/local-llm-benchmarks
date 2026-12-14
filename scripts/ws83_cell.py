#!/usr/bin/env python3
"""WS83 adaptive-stop calibration pilot cell: clone of ws79_cell.py with deltas:
  - results dir + tag prefix ws83, ports 4683x.
  - adaptive args: ADAPT_THRESH arg added to srv_cmd as
    --reasoning-budget 8192 --reasoning-budget-adaptive THRESH (minrun 256 / run 3 = code defaults).
  - first-cell proof gate: any cell whose thinking length < 256 tokens => ARM VOID
    (adaptive fired before minrun).
usage: ws83_cell.py <port> <tag> <threshold> <seed>
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

PORT = int(sys.argv[1])
TAG = sys.argv[2]
ADAPT = sys.argv[3]
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 42
BUDGET = 8192
PASSES = "1"
THINK = "on"
DATASET = "medium40"
GPU = "0"

BIN = "/home/caimlas/git/posmask-eval/build/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results/ws83"
BASE = "http://127.0.0.1:%d" % PORT
JF = "%s/ws83-%s.jsonl" % (RES, TAG)
RF = "%s/ws83-%s-raw.jsonl" % (RES, TAG)
CF = "%s/ws83-%s-candidates.json" % (RES, TAG)
LOG = "%s/ws83-%s-server.log" % (RES, TAG)
POISON_SHA = "29067356b968f9e2"
PROOF_LINE = "loop lora: core=96 coda=72 gated=yes disabled_env=0"
MAXTOK = 24576
MINRUN = 256

MSGS_F = "/home/caimlas/ws63-prompts/lcb_msgs_medium40.json"
QIDS_F = "/home/caimlas/llm-benchmarks/scripts/lcb-harness/medium40.json"

def log(msg):
    print("%s %s" % (time.strftime("%F %T"), msg), flush=True)

def http(path, data=None, timeout=3600):
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if data is not None else None
    if body:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

def extract_code(text):
    outputlines = text.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1 : indexlines[-1]])

def foreign_servers():
    try:
        r = subprocess.run(["pgrep", "-f", "build/bin/llama-server"],
                           capture_output=True, text=True, timeout=10)
        return [int(x) for x in r.stdout.split()]
    except Exception:
        return []

msgs = json.load(open(MSGS_F))
qids = json.load(open(QIDS_F))["picked"]
os.makedirs(RES, exist_ok=True)

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = GPU
env["LLAMA_LOOPED_PASSES"] = PASSES
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
env.pop("LLAMA_LOOPED_DISABLE_LORA", None)

srv_cmd = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "32768",
           "--parallel", "1", "--jinja", "--reasoning-format", "deepseek",
           "-lv", "5", "--metrics", "--host", "127.0.0.1", "--port", str(PORT),
           "--reasoning-budget", str(BUDGET),
           "--reasoning-budget-adaptive", ADAPT]
log("SRV CMD: " + " ".join(srv_cmd) + " (env LLAMA_LOOPED_PASSES=%s MAXTOK=%s SEED=%s DATASET=%s)" % (PASSES, MAXTOK, SEED, DATASET))

srv = subprocess.Popen(srv_cmd, stdout=open(LOG, "w"), stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(240):
        try:
            http("/health", timeout=5); break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("server never came up")

    time.sleep(3)
    blob = open(LOG).read()
    proof = re.findall(r"loop lora:.*", blob)
    if PROOF_LINE not in blob:
        raise RuntimeError("ARM VOID: activation line mismatch: %r" % proof)
    with open("%s/ws83-%s.proof" % (RES, TAG), "w") as f:
        f.write("\n".join(proof) + "\n")
        f.write("CMD: " + " ".join(srv_cmd) + "\n")
        f.write("BUDGET: %s  ADAPTIVE: %s  THINK: %s  PASSES: %s  SEED: %s  DATASET: %s  MAXTOK: %s\n" % (BUDGET, ADAPT, THINK, PASSES, SEED, DATASET, MAXTOK))
    log("PROOF OK: " + PROOF_LINE)

    outj = open(JF, "w"); outr = open(RF, "w")
    cands = {}
    for qi, q in enumerate(qids):
        others = [p for p in foreign_servers() if p != srv.pid]
        if others:
            log("FOREIGN llama-server %s on host - pausing 15min x4" % others)
            for attempt in range(4):
                time.sleep(900)
                others = [p for p in foreign_servers() if p != srv.pid]
                if not others:
                    log("FOREIGN cleared after %d x15min" % (attempt + 1)); break
            else:
                log("FOREIGN still %s after 60min - continuing anyway" % others)
        body = {"messages": msgs[q], "max_tokens": MAXTOK, "seed": SEED,
                "temperature": 0.0, "stream": False, "cache_prompt": False}
        t0 = time.time()
        r = json.loads(http("/v1/chat/completions", body))
        ch = r["choices"][0]
        msg = ch["message"]
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        n_think = len(reasoning.split())
        raw = reasoning + "||" + content
        finish = ch.get("finish_reason", "")
        sha16 = hashlib.sha1(raw.encode()).hexdigest()[:16]
        m = re.search(r"(.)\1{40,}", raw)
        code = extract_code(raw)
        cands[q] = [code]
        outj.write(json.dumps({"q": q, "tag": TAG, "seed": SEED, "finish": finish,
                               "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
                               "poison_sha": (sha16 == POISON_SHA),
                               "pos0_poison": bool(m and m.start() < 8),
                               "sha16": sha16, "sec": round(time.time() - t0, 1),
                               "n_think_words": n_think,
                               "tok": r.get("usage", {}).get("completion_tokens", 0)}) + "\n")
        outr.write(json.dumps({"q": q, "text": raw, "finish": finish, "sha16": sha16}) + "\n")
        outj.flush(); outr.flush()
        if qi == 0:
            tok0 = r.get("usage", {}).get("completion_tokens", 0)
            log("ADAPTIVE-PROOF first cell q=%s tok=%s finish=%s" % (q, tok0, finish))
            if tok0 < MINRUN:
                raise RuntimeError("ARM VOID: first-cell gen %s tok < minrun %s - adaptive fired early" % (tok0, MINRUN))
    json.dump(cands, open(CF, "w"))
finally:
    srv.terminate()
    try:
        srv.wait(timeout=30)
    except Exception:
        srv.kill()
print("DONE", TAG, "adaptive=%s budget=%s seed=%s" % (ADAPT, BUDGET, SEED))
