#!/usr/bin/env python3
"""WS63: medium-40 decisive depth-quality ladder cell driver.

Clone of ws62_cell.py with ONLY these deltas:
  - results dir ws63, tag prefix ws63, ports passed in (464xx).
  - prompts file ~/ws63-prompts/lcb_msgs_medium40.json, qids from medium40.json.
  - max_tokens 8192 under -c 16384 server (medium problems need thinking room).
Kept identical: greedy temp 0 seed per arm, BI=1, -fa on, LLAMA_LOOPED_DISABLE_LORA
per arm, activation proof capture (no proof line => arm VOID).
usage: ws63_cell.py <port> <tag> <model:van|ship> <passes:T> <mtp:on|off> <seed> [gpu:0] [lora:on]
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

PORT = int(sys.argv[1])
TAG = sys.argv[2]
MODEL_KIND = sys.argv[3]        # van -> stock, ship -> looped-omega0
PASSES = sys.argv[4]            # "1" / "2" / "3"
MTP = sys.argv[5] == "on"
SEED = int(sys.argv[6])
GPU = sys.argv[7] if len(sys.argv) > 7 else "0"
LORA = (sys.argv[8] if len(sys.argv) > 8 else "on")

BIN = "/home/caimlas/git/posmask-eval/build/bin/llama-server"
MODEL = ("/home/caimlas/models/Bonsai-PTQ1_0-stock.gguf" if MODEL_KIND == "van"
         else "/home/caimlas/models/looped-omega0-vendorhead.gguf")
RES = "/home/caimlas/llm-benchmarks/results/ws63"
BASE = "http://127.0.0.1:%d" % PORT
JF = "%s/ws63-%s.jsonl" % (RES, TAG)
RF = "%s/ws63-%s-raw.jsonl" % (RES, TAG)
CF = "%s/ws63-%s-candidates.json" % (RES, TAG)
LOG = "%s/ws63-%s-server.log" % (RES, TAG)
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
    outputlines = text.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1 : indexlines[-1]])

msgs = json.load(open("/home/caimlas/ws63-prompts/lcb_msgs_medium40.json"))
qids = json.load(open("/home/caimlas/llm-benchmarks/scripts/lcb-harness/medium40.json"))["picked"]

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = GPU
env["LLAMA_LOOPED_PASSES"] = PASSES
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
if LORA == "off":
    env["LLAMA_LOOPED_DISABLE_LORA"] = "1"
else:
    env.pop("LLAMA_LOOPED_DISABLE_LORA", None)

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

    # ACTIVATION PROOF (protocol requirement): require the "loop lora:" log line
    # consistent with this arm (fail-fast -> arm VOID for lora-on arms, C5 doctrine).
    time.sleep(5)
    with open(LOG) as f:
        blob = f.read()
    proof = re.findall(r"loop lora:.*", blob)
    if LORA == "on" and MODEL_KIND == "ship" and not proof:
        raise RuntimeError("ARM VOID: no loop-lora activation line for lora-on arm")
    open("%s/ws63-%s.proof" % (RES, TAG), "w").write("\n".join(proof) + "\n")

    outj = open(JF, "w"); outr = open(RF, "w")
    cands = {}
    for q in qids:
        body = {"messages": msgs[q], "max_tokens": 8192, "seed": SEED,
                "temperature": 0.0, "stream": False, "cache_prompt": False}
        t0 = time.time()
        r = json.loads(http("/v1/chat/completions", body))
        ch = r["choices"][0]
        msg = ch["message"]
        raw = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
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
print("DONE", TAG, "lora=%s passes=%s mtp=%s seed=%s" % (LORA, PASSES, MTP, SEED))
