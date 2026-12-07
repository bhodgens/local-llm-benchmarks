#!/usr/bin/env python3
"""WS47: n=20 LCB cell, FA ON + GGML_CUDA_BATCH_INVARIANT=1 + MTP, looped depth T.
Self-contained (bypasses LCB python env): runs the 20 ws25 qids from ws32-prompts/
lcb_msgs.json against a launched llama-server, records per-request wall/poison/sha
jsonl incrementally (resumable across preemptions), extracts the last ```python
block per prompt into a candidate file for offline grading.
usage: ws47_cell.py <T> <port> <tag> [--nomtp] [--start N]
Stdlib only. Kill (SIGTERM) is safe: partial jsonl+candidates are kept.
"""
import json, os, re, subprocess, sys, time, urllib.request, hashlib

T = int(sys.argv[1])
PORT = int(sys.argv[2])
TAG = sys.argv[3]
NOMTP = "--nomtp" in sys.argv
START = int(sys.argv[sys.argv.index("--start") + 1]) if "--start" in sys.argv else 0

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results"
BASE = "http://127.0.0.1:%d" % PORT
JF = "%s/ws47-%s.jsonl" % (RES, TAG)
CF = "%s/ws47-%s-candidates.json" % (RES, TAG)
LOG = "%s/ws47-%s-server.log" % (RES, TAG)
POISON_SHA = "29067356b968f9e2"
SPEC = ([] if NOMTP else
        ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
         "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"])
_req_timeout = 660  # per-request cap so a yield never blocks past the window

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
    # identical to lcb_runner.utils.extraction_utils.extract_code (OpenAIChat style)
    outputlines = text.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1 : indexlines[-1]])

msgs = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
qids = json.load(open("/home/caimlas/ws25-qids.json"))

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = str(T)
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
log = open(LOG, "a")
log.write("\n=== WS47 session start %s T=%d ===\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), T))
log.flush()
proc = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "8192",
    "--parallel", "1", "--temp", "0", "--jinja", "--reasoning-format", "deepseek",
    "-lv", "5", "--metrics", "--host", "127.0.0.1", "--port", str(PORT)] + SPEC,
    stdout=log, stderr=subprocess.STDOUT, env=env)
open("/tmp/ws47-%s.pid" % TAG, "w").write(str(proc.pid))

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
    rec.write(json.dumps({"q": "SESSION", "tag": TAG, "T": T,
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
            out = {"q": q, "T": T, "tag": TAG, "finish": ch.get("finish_reason"),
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
            out = {"q": q, "T": T, "tag": TAG, "err": str(e)[:150]}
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
    if "--curve" in sys.argv:
        for pf in ("long_1", "long_2"):
            prompt = open("/home/caimlas/ws28-prompts/%s.txt" % pf).read()
            body = {"messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 2048, "temperature": 0,
                    "cache_prompt": False, "stream": False}
            t0 = time.time()
            try:
                r = json.loads(http("/v1/chat/completions", body))
                txt = (r["choices"][0]["message"].get("reasoning_content") or "") + "||" + \
                      (r["choices"][0]["message"].get("content") or "")
                m = re.search(r"(.)\1{40,}", txt)
                out = {"q": "curve-" + pf, "T": T, "tag": TAG,
                       "wall": m.group(1) if m else "", "pos": (m.start() if m else -1),
                       "sec": round(time.time() - t0, 1),
                       "tok": r.get("usage", {}).get("completion_tokens")}
            except Exception as e:
                out = {"q": "curve-" + pf, "T": T, "tag": TAG, "err": str(e)[:150]}
            print(json.dumps(out), flush=True)
            rec2 = open(JF, "a"); rec2.write(json.dumps(out) + "\n"); rec2.close()
    print("WS47-DONE %s" % TAG, flush=True)
finally:
    shutdown()
