#!/usr/bin/env python3
"""WS59: n=75 easy quality-ladder cell driver.
Copy of ws58_cell.py with ONLY: qid file -> easy75 picked list, msgs ->
ws59-prompts/lcb_msgs_easy75.json (verified identical composition on overlap),
sampling -> greedy temp 0 (this is the LADDER, not the sampling run),
GPU selectable via 7th arg, results dir ws59, tag prefix ws59.
Server config fixed for every arm: -ngl 999 -c 8192 -fa on --jinja
--reasoning-format deepseek --parallel 1 --port UNIQUE,
GGML_CUDA_BATCH_INVARIANT=1, posmask DEFAULT ON (ship path), max_tokens 4096.
usage: ws59_cell.py <port> <tag> <model:van|ship> <passes:T> <mtp:on|off> <seed> [gpu:0]
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

PORT = int(sys.argv[1])
TAG = sys.argv[2]
MODEL_KIND = sys.argv[3]        # van -> stock, ship -> looped-omega0
PASSES = sys.argv[4]            # "1" / "2" / "3"
MTP = sys.argv[5] == "on"
SEED = int(sys.argv[6])
GPU = sys.argv[7] if len(sys.argv) > 7 else "0"

BIN = "/home/caimlas/git/posmask-eval/build/bin/llama-server"
MODEL = ("/home/caimlas/models/Bonsai-PTQ1_0-stock.gguf" if MODEL_KIND == "van"
         else "/home/caimlas/models/looped-omega0-vendorhead.gguf")
RES = "/home/caimlas/llm-benchmarks/results/ws59"
BASE = "http://127.0.0.1:%d" % PORT
JF = "%s/ws59-%s.jsonl" % (RES, TAG)
RF = "%s/ws59-%s-raw.jsonl" % (RES, TAG)
CF = "%s/ws59-%s-candidates.json" % (RES, TAG)
LOG = "%s/ws59-%s-server.log" % (RES, TAG)
POISON_SHA = "29067356b968f9e2"
SPEC = (["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
         "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"] if MTP else [])
SAMPLING = {"temperature": 0.0}
_req_timeout = 1200

def http(path, data=None, timeout=1800):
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

msgs = json.load(open("/home/caimlas/ws59-prompts/lcb_msgs_easy75.json"))
qids = json.load(open("/home/caimlas/llm-benchmarks/scripts/lcb-harness/easy75.json"))["picked"]

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = GPU
env["LLAMA_LOOPED_PASSES"] = PASSES
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
env.pop("LLAMA_ATTN_POS_MASK_DISABLE", None)   # posmask default ON
os.makedirs(RES, exist_ok=True)
log = open(LOG, "a")
log.write("\n=== WS59 session start %s tag=%s model=%s T=%s mtp=%s seed=%d gpu=%s ===\n" % (
    time.strftime("%Y-%m-%dT%H:%M:%S"), TAG, MODEL_KIND, PASSES, MTP, SEED, GPU))
log.flush()
proc = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "8192",
    "--parallel", "1", "--jinja", "--reasoning-format", "deepseek",
    "-lv", "5", "--metrics", "--host", "127.0.0.1", "--port", str(PORT)] + SPEC,
    stdout=log, stderr=subprocess.STDOUT, env=env)
open("/tmp/ws59-%s.pid" % TAG, "w").write(str(proc.pid))

def shutdown():
    try:
        proc.terminate()
        for _ in range(30):
            if proc.poll() is not None:
                break
            time.sleep(1)
        if proc.poll() is None:
            proc.kill()
    except Exception:
        pass

try:
    ok = 0
    t0 = time.time()
    while time.time() - t0 < 600:
        if proc.poll() is not None:
            raise SystemExit("server died: " + open(LOG, errors="ignore").read()[-500:])
        try:
            if json.loads(http("/health", timeout=3)).get("status") in ("ok", "no error"):
                ok = 1
                break
        except Exception:
            pass
        time.sleep(3)
    if not ok:
        raise SystemExit("server not healthy in 600s")
    done = set()
    if os.path.exists(JF):
        for l in open(JF):
            try:
                r = json.loads(l)
                if "err" not in r and r.get("q") != "SESSION":
                    done.add(r["q"])
            except Exception:
                pass
    rec = open(JF, "a")
    raw = open(RF, "a")
    rec.write(json.dumps({"q": "SESSION", "tag": TAG, "model": MODEL_KIND,
                          "passes": PASSES, "mtp": MTP, "seed": SEED, "gpu": GPU,
                          "posmask": "on(ship-default)",
                          "sampling": SAMPLING,
                          "start": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
    rec.flush()
    cands = json.load(open(CF)) if os.path.exists(CF) else {}
    for q in qids:
        if q in done:
            continue
        body = {"messages": msgs[q], "max_tokens": 4096, "seed": SEED,
                "cache_prompt": True, "stream": False}
        body.update(SAMPLING)
        t0 = time.time()
        try:
            r = json.loads(http("/v1/chat/completions", body))
            ch = r["choices"][0]
            msg = ch["message"]
            txt = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
            m = re.search(r"(.)\1{40,}", txt)
            sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
            out = {"q": q, "tag": TAG, "seed": SEED, "finish": ch.get("finish_reason"),
                   "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
                   "poison_sha": sha == POISON_SHA,
                   "pos0_poison": bool((m and m.start() == 0) or sha == POISON_SHA),
                   "sha16": sha, "sec": round(time.time() - t0, 1),
                   "tok": r.get("usage", {}).get("completion_tokens")}
            tm = r.get("timings") or {}
            out["pp_tps"] = tm.get("prompt_per_second")
            out["tg_tps"] = tm.get("predicted_per_second")
            raw.write(json.dumps({"q": q, "text": txt,
                                  "finish": ch.get("finish_reason"),
                                  "sha16": sha}) + "\n")
            raw.flush()
            cands[q] = [extract_code(txt)]
        except Exception as e:
            out = {"q": q, "tag": TAG, "err": str(e)[:150]}
            rec.write(json.dumps(out) + "\n")
            rec.flush()
            print(json.dumps(out), flush=True)
            break
        rec.write(json.dumps(out) + "\n")
        rec.flush()
        json.dump(cands, open(CF, "w"))
        print(json.dumps({k: v for k, v in out.items() if k != "text"}), flush=True)
    rec.close()
    raw.close()
    json.dump(cands, open(CF, "w"))
    print("WS59-DONE %s" % TAG, flush=True)
finally:
    shutdown()
