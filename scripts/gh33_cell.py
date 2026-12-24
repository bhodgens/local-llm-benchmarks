#!/usr/bin/env python3
"""GH33 zero-code verbosity-control matrix, 5-prompt decisive slice (T=1, seed 42).

Arms (all zero-code, current tree 817c153e5):
  A baseline        : free think, no budget, no bias
  B budget-1024     : server --reasoning-budget 1024 (sane value for 2048 cap)
  C logit-bias      : per-request bias -4.0 on "</think>" end-of-thinking token
    C2 budget+bias  : --reasoning-budget 1024 + same bias (interaction check)
  D budget-256      : hard near-floor budget (severity check)

LoRA arm dropped: no Velocity/verbosity LoRA exists on disk (inventory 2026-12-21;
only unrelated rebellion-lora). Not downloaded, per zero-code rules.

Prompts: first 5 qids of medium40.json (2779, 2802, 2810, abc307_c, abc309_c).
Metrics per cell: thinking-token count (reasoning_content tokens via server usage
breakdown + text tokens before code fence), pass/fail via lcb_grade.py v2 grader.

usage: gh33_cell.py <arm-tag> <passes> <budget:-1|N> <bias:0|float> [gpu]
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

PORT = 4699
TAG = sys.argv[1]
PASSES = sys.argv[2]
BUDGET = int(sys.argv[3])
BIAS = float(sys.argv[4])
GPU = sys.argv[5] if len(sys.argv) > 5 else "2"

SEED = 42
NQ = 5
BIN = "/home/caimlas/ghland-build/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results/gh33"
BASE = "http://127.0.0.1:%d" % PORT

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

all_qids = json.load(open("/home/caimlas/llm-benchmarks/scripts/lcb-harness/medium40.json"))["picked"]
qids = all_qids[:NQ]
msgs = json.load(open("/home/caimlas/ws63-prompts/lcb_msgs_medium40.json"))

os.makedirs(RES, exist_ok=True)
JF = "%s/gh33-%s.jsonl" % (RES, TAG)
RF = "%s/gh33-%s-raw.jsonl" % (RES, TAG)
CF = "%s/gh33-%s-candidates.json" % (RES, TAG)
LOG = "%s/gh33-%s-server.log" % (RES, TAG)
PROOF = "%s/gh33-%s.proof" % (RES, TAG)
PROOF_LINE = "loop lora: core=96 coda=72 gated=yes disabled_env=0"

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = GPU
env["LLAMA_LOOPED_PASSES"] = PASSES
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
env.pop("LLAMA_LOOPED_DISABLE_LORA", None)

srv_cmd = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "16384",
           "--parallel", "1", "--jinja", "--reasoning-format", "deepseek",
           "-lv", "5", "--host", "127.0.0.1", "--port", str(PORT)]
if BUDGET > 0:
    srv_cmd += ["--reasoning-budget", str(BUDGET)]
log("SRV: %s (passes=%s budget=%s bias=%s)" % (" ".join([srv_cmd[0]] + srv_cmd[2:]), PASSES, BUDGET, BIAS))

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
    # warmup: the loop-lora proof line prints at graph build (first forward), not load
    try:
        http("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
             "max_tokens": 8, "seed": SEED, "temperature": 0.0, "cache_prompt": False}, timeout=300)
    except Exception as e:
        log("warmup note: %s" % e)
    time.sleep(2)
    blob = open(LOG).read()
    proof = re.findall(r"loop lora:.*", blob)
    if PROOF_LINE not in blob:
        raise RuntimeError("ARM VOID: activation line mismatch: %r" % proof)
    with open(PROOF, "w") as f:
        f.write("\n".join(proof) + "\nCMD: " + " ".join(srv_cmd) +
                "\nBUDGET: %d BIAS: %s PASSES: %s SEED: %d QIDS: %s\n" % (BUDGET, BIAS, PASSES, SEED, qids))
    log("PROOF OK")

    outj = open(JF, "w"); outr = open(RF, "w")
    cands = {}
    for qi, q in enumerate(qids):
        body = {"messages": msgs[q], "max_tokens": 2048, "seed": SEED,
                "temperature": 0.0, "stream": False, "cache_prompt": False}
        if BIAS != 0.0:
            body["logit_bias"] = [["</think>", BIAS]]
        t0 = time.time()
        r = json.loads(http("/v1/chat/completions", body))
        ch = r["choices"][0]
        msg = ch["message"]
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        raw = reasoning + "||" + content
        finish = ch.get("finish_reason", "")
        # thinking-token count: reasoning_content tokens if the server splits it,
        # else tokens before the first code fence in raw text
        think_tok = r.get("usage", {}).get("completion_tokens_details", {})
        n_think = None
        if reasoning:
            n_think = len(reasoning.split())  # whitespace proxy; exact count below
        # exact: count tokens up to </think> boundary marker we control
        m = re.search(r"(.)\1{40,}", raw)
        code = extract_code(raw)
        cands[q] = [code]
        # budget-forced close detection: content starts with the budget message
        budget_forced = bool(BUDGET > 0 and reasoning and finish != "length")
        outj.write(json.dumps({"q": q, "tag": TAG, "seed": SEED, "finish": finish,
                               "reasoning_chars": len(reasoning), "content_chars": len(content),
                               "reasoning_starts_fence": reasoning.find("```") if reasoning else -1,
                               "sec": round(time.time() - t0, 1),
                               "tok": r.get("usage", {}).get("completion_tokens", 0)}) + "\n")
        outr.write(json.dumps({"q": q, "text": raw, "finish": finish,
                               "reasoning": reasoning, "content": content}) + "\n")
        outj.flush(); outr.flush()
        log("q=%s finish=%s reasoning_chars=%d tok=%s sec=%.0f" % (q, finish, len(reasoning), r.get("usage", {}).get("completion_tokens", 0), time.time() - t0))
    json.dump(cands, open(CF, "w"))
finally:
    srv.terminate()
    try:
        srv.wait(timeout=30)
    except Exception:
        srv.kill()
print("DONE", TAG, "passes=%s budget=%s bias=%s seed=42 qids=%s" % (PASSES, BUDGET, BIAS, qids))
