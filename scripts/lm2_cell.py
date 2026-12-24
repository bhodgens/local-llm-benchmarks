#!/usr/bin/env python3
"""Loopmatrix: loop-on/off x MTP-off/on, loop-lora DISABLED (isolation of the loop
component and MTP from the adapter). Clone of ws63_cell.py, fixed BIN, lora force-off,
MTP toggleable, medium-40 fixture, greedy seed 42, activation proof per arm."""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

PORT = int(sys.argv[1])
TAG = sys.argv[2]
PASSES = sys.argv[3]            # "1"/"2"/"3"
MTP = sys.argv[4] == "on"
GPU = sys.argv[5]               # "0"/"1"

BIN = "/home/caimlas/git/main-src/build86/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results/loopmatrix2"
BASE = "http://127.0.0.1:%d" % PORT
JF = "%s/lm-%s.jsonl" % (RES, TAG)
RF = "%s/lm-%s-raw.jsonl" % (RES, TAG)
CF = "%s/lm-%s-candidates.json" % (RES, TAG)
LOG = "%s/lm-%s-server.log" % (RES, TAG)
POISON_SHA = "29067356b968f9e2"
SPEC = (["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
         "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"] if MTP else [])
_req_timeout = 2400

def http(path, data=None, timeout=3600):
    t = _req_timeout if data is not None and "completions" in path else timeout
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if data is not None else None
    if body:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=t) as r:
        return r.read().decode()

def extract_code(text):
    lines = text.split("\n")
    idx = [i for i, l in enumerate(lines) if "```" in l]
    if len(idx) < 2:
        return ""
    return "\n".join(lines[idx[-2] + 1: idx[-1]])

msgs = json.load(open("/home/caimlas/ws63-prompts/lcb_msgs_medium40.json"))
qids = json.load(open("/home/caimlas/llm-benchmarks/scripts/lcb-harness/medium40.json"))["picked"]

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = GPU
env["LLAMA_LOOPED_PASSES"] = PASSES
LORA = sys.argv[6] if len(sys.argv) > 6 else "off"
if LORA == "on":
    env.pop("LLAMA_LOOPED_DISABLE_LORA", None)  # kill-switch is presence-based
else:
    env["LLAMA_LOOPED_DISABLE_LORA"] = "1"
env["GGML_CUDA_BATCH_INVARIANT"] = "1"

srv = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "16384",
                        "--parallel", "1", "--jinja", "--reasoning-format", "deepseek",
                        "-lv", "5", "--metrics", "--host", "127.0.0.1",
                        "--port", str(PORT)] + SPEC,
                       stdout=open(LOG, "w"), stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(180):
        try:
            http("/health"); break
        except Exception:
            time.sleep(1)
    else:
        raise RuntimeError("server never came up")

    # activation proof: looped graph passes + loop lora: disabled_env=1
    time.sleep(5)
    with open(LOG) as f:
        blob = f.read()
    proof = re.findall(r"loop lora:.*", blob)
    passes = re.findall(r"looped graph passes = (%d)\b" % int(PASSES), blob)
    if not passes:
        raise RuntimeError("ARM VOID: 'looped graph passes = %s' not logged" % PASSES)
    open("%s/lm-%s.proof" % (RES, TAG), "w").write(
        "passes=%s lora=%s\n%s\n" % (PASSES, LORA, "\n".join(proof)))

    outj = open(JF, "w"); outr = open(RF, "w")
    cands = {}
    for q in qids:
        body = {"messages": msgs[q], "max_tokens": 8192, "seed": 42,
                "temperature": 0.0, "stream": False, "cache_prompt": False}
        t0 = time.time()
        r = json.loads(http("/v1/chat/completions", body))
        msg = r["choices"][0]["message"]
        raw = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
        finish = r["choices"][0].get("finish_reason", "")
        sha16 = hashlib.sha1(raw.encode()).hexdigest()[:16]
        m = re.search(r"(.)\1{40,}", raw)
        code = extract_code(raw)
        cands[q] = [code]
        outj.write(json.dumps({"q": q, "tag": TAG, "seed": 42, "finish": finish,
                               "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
                               "poison_sha": (sha16 == POISON_SHA),
                               "pos0_poison": bool(m and m.start() < 8),
                               "sha16": sha16, "sec": round(time.time() - t0, 1),
                               "tok": r.get("usage", {}).get("completion_tokens", 0)}) + "\n")
        outr.write(json.dumps({"q": q, "text": raw, "finish": finish, "sha16": sha16}) + "\n")
        outj.flush(); outr.flush()
    json.dump(cands, open(CF, "w"))
finally:
    srv.terminate()
    try:
        srv.wait(timeout=30)
    except Exception:
        srv.kill()
print("DONE", TAG, "passes=%s mtp=%s lora=%s" % (PASSES, sys.argv[4], LORA))
