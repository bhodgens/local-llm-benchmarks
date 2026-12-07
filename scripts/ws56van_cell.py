#!/usr/bin/env python3
"""WS56-van gate: n=20 LCB VANILLA (stock Bonsai-PTQ1_0, no loop, no MTP).
Fork of ws55_cell.py: MODEL -> stock gguf, SPEC -> [] (no MTP draft),
FA arm selectable, RES -> results/ws56van, prefix van-.
usage: ws56van_cell.py <port> <tag> --fa on|off [--bi] [--disable] [--start N]
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

PORT = int(sys.argv[1])
TAG = sys.argv[2]
FA = sys.argv[sys.argv.index("--fa") + 1] if "--fa" in sys.argv else "off"
BI = "--bi" in sys.argv
DISABLE = "--disable" in sys.argv
START = int(sys.argv[sys.argv.index("--start") + 1]) if "--start" in sys.argv else 0

BIN = "/home/caimlas/git/posmask-eval/build/bin/llama-server"
MODEL = "/home/caimlas/models/Bonsai-PTQ1_0-stock.gguf"
RES = "/home/caimlas/llm-benchmarks/results/ws56van"
BASE = "http://127.0.0.1:%d" % PORT
JF = "%s/van-%s.jsonl" % (RES, TAG)
CF = "%s/van-%s-candidates.json" % (RES, TAG)
LOG = "%s/van-%s-server.log" % (RES, TAG)
POISON_SHA = "29067356b968f9e2"
SPEC = []  # vanilla: stock file has no nextn head; MTP structurally off
_req_timeout = 660

def http(path, data=None, timeout=1800):
    global _req_timeout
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

msgs = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
qids = json.load(open("/home/caimlas/ws25-qids.json"))

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = "1"  # vanilla: single pass
if BI:
    env["GGML_CUDA_BATCH_INVARIANT"] = "1"
else:
    env.pop("GGML_CUDA_BATCH_INVARIANT", None)
if DISABLE:
    env["LLAMA_ATTN_POS_MASK_DISABLE"] = "1"
else:
    env.pop("LLAMA_ATTN_POS_MASK_DISABLE", None)
log = open(LOG, "a")
log.write("\n=== WS56VAN session start %s fa=%s bi=%s disable=%s ===\n" % (
    time.strftime("%Y-%m-%dT%H:%M:%S"), FA, BI, DISABLE))
log.flush()
proc = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", FA, "-c", "8192",
    "--parallel", "1", "--temp", "0", "--jinja", "--reasoning-format", "deepseek",
    "-lv", "5", "--metrics", "--host", "127.0.0.1", "--port", str(PORT)] + SPEC,
    stdout=log, stderr=subprocess.STDOUT, env=env)
open("/tmp/ws56van-%s.pid" % TAG, "w").write(str(proc.pid))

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
    while time.time() - t0 < 420:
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
        raise SystemExit("server not healthy in 420s")
    done = set()
    if os.path.exists(JF):
        for l in open(JF):
            try:
                r = json.loads(l)
                if "err" not in r:
                    done.add(r["q"])
            except Exception:
                pass
    rec = open(JF, "a")
    rec.write(json.dumps({"q": "SESSION", "tag": TAG, "fa": FA, "bi": BI,
                          "start": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
    rec.flush()
    cands = json.load(open(CF)) if os.path.exists(CF) else {}
    for q in qids[START:]:
        if q in done:
            continue
        body = {"messages": msgs[q], "max_tokens": 4096, "temperature": 0,
                "cache_prompt": True, "stream": False}
        t0 = time.time()
        try:
            r = json.loads(http("/v1/chat/completions", body))
            ch = r["choices"][0]
            msg = ch["message"]
            txt = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
            m = re.search(r"(.)\1{40,}", txt)
            sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
            out = {"q": q, "tag": TAG, "fa": FA, "finish": ch.get("finish_reason"),
                   "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
                   "poison_sha": sha == POISON_SHA,
                   "pos0_poison": bool((m and m.start() == 0) or sha == POISON_SHA),
                   "sha16": sha, "sec": round(time.time() - t0, 1),
                   "tok": r.get("usage", {}).get("completion_tokens")}
            tm = r.get("timings") or {}
            out["pp_tps"] = tm.get("prompt_per_second")
            out["tg_tps"] = tm.get("predicted_per_second")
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
        print(json.dumps(out), flush=True)
    rec.close()
    json.dump(cands, open(CF, "w"))
    print("WS56VAN-DONE %s" % TAG, flush=True)
finally:
    shutdown()
