#!/usr/bin/env python3
"""WS81: #37 r2 ship-model tau A/B cell (legacy vs STAGED=1 vs STAGED=2).

Clone of ws73_cell.py with deltas:
  - per-arm env LLAMA_MTP_STAGED ("" = legacy unset, "1", "2").
  - medium40 LCB prompt q0 (real prompt), tg256 x3 reps, seed 42, greedy.
  - lossless leg: 32-token greedy on the SAME server (drafting on) vs a
    drafting-off reference server (ws81_off arm) - caller compares outputs.
  - proof gates: staged route line present iff STAGED>0, absent on legacy;
    both distinct proof lines tracked separately.
usage: ws81_cell.py <port> <tag> <staged:legacy|1|2|off> [qids:N]
"""
import json, os, re, signal, statistics, subprocess, sys, time, urllib.request, hashlib

PORT = int(sys.argv[1])
TAG = sys.argv[2]
STAGED = sys.argv[3]            # legacy | 1 | 2 | off (off = drafting disabled)
NQ = int(sys.argv[4].split(":")[-1]) if len(sys.argv) > 4 else 3

MTP = STAGED != "off"
BIN = "/home/caimlas/git/posmask-eval/build/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results/ws81"
BASE = "http://127.0.0.1:%d" % PORT
LOGP = "%s/ws81-%s-server.log" % (RES, TAG)
JF = "%s/ws81-%s-raw.jsonl" % (RES, TAG)
TG = 256
SPEC = (["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
         "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"] if MTP else [])

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = "3"
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
if STAGED == "legacy" or STAGED == "off":
    env.pop("LLAMA_MTP_STAGED", None)
else:
    env["LLAMA_MTP_STAGED"] = STAGED

def http(path, data=None, timeout=1800):
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if body_data_needed(data) else None
    if body:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

def body_data_needed(data):
    return data is not None

os.makedirs(RES, exist_ok=True)
log = open(LOGP, "w")
args = [BIN, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", "8192",
        "--parallel", "1", "--temp", "0", "--jinja",
        "--reasoning-format", "deepseek", "-lv", "5", "--no-warmup",
        "--host", "127.0.0.1", "--port", str(PORT)] + SPEC
proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                        env=env, preexec_fn=os.setsid)
try:
    ok = 0
    t0 = time.time()
    while time.time() - t0 < 420:
        if proc.poll() is not None:
            raise SystemExit(TAG + ": server died")
        try:
            if json.loads(http("/health", timeout=3)):
                ok = 1
                break
        except Exception:
            pass
        time.sleep(3)
    if not ok:
        raise SystemExit(TAG + ": unhealthy")

    t1 = time.time()
    while time.time() - t1 < 300:
        if "model loaded" in open(LOGP, errors="ignore").read():
            break
        if proc.poll() is not None:
            raise SystemExit(TAG + ": server died during load")
        time.sleep(3)
    else:
        raise SystemExit(TAG + ": model never finished loading")

    msgs = json.load(open("/home/caimlas/ws63-prompts/lcb_msgs_medium40.json"))
    qids = json.load(open("/home/caimlas/llm-benchmarks/scripts/lcb-harness/medium40.json"))["picked"]

    vals, toks, walls = [], [], 0
    outj = open(JF, "w")
    # main leg: tg256 x 3 reps over first NQ LCB problems, seed 42
    for rep in range(3):
        for qi in range(NQ):
            q = qids[qi]
            body = {"messages": msgs[q], "max_tokens": TG, "temperature": 0,
                    "seed": 42, "cache_prompt": False, "stream": False}
            r = json.loads(http("/v1/chat/completions", body))
            m = r["choices"][0]["message"]
            txt = (m.get("reasoning_content") or "") + "||" + (m.get("content") or "")
            if re.search(r"(.)\1{40,}", txt):
                walls += 1
            t = r.get("timings") or {}
            ct = r.get("usage", {}).get("completion_tokens", 0)
            if t.get("predicted_ms"):
                toks.append(ct)
                vals.append(ct / (t["predicted_ms"] / 1000))
            outj.write(json.dumps({"q": q, "rep": rep,
                                   "sha16": hashlib.sha1(txt.encode()).hexdigest()[:16],
                                   "tok": ct, "tps": round(vals[-1], 1)}) + "\n")
            outj.flush()
    # lossless leg: 32-token greedy x1 per problem on this same server
    los = []
    for qi in range(NQ):
        q = qids[qi]
        body = {"messages": msgs[q], "max_tokens": 32, "temperature": 0,
                "seed": 42, "cache_prompt": False, "stream": False}
        r = json.loads(http("/v1/chat/completions", body))
        m = r["choices"][0]["message"]
        txt = (m.get("reasoning_content") or "") + "||" + (m.get("content") or "")
        los.append({"q": q, "sha16": hashlib.sha1(txt.encode()).hexdigest()[:16],
                    "head": txt[:96]})
    with open("%s/ws81-%s-lossless.json" % (RES, TAG), "w") as f:
        json.dump(los, f)

    time.sleep(2)
    log.flush()
    blob = open(LOGP, errors="ignore").read()

    s1 = re.findall(r"mtp draft: staged looped hidden.*", blob)
    s2 = re.findall(r"mtp draft: block graph on pre-norm staged hidden.*", blob)
    lora = re.findall(r"loop lora:.*", blob)
    faon = re.findall(r"flash_attn\s+= enabled", blob)
    with open("%s/ws81-%s.proof" % (RES, TAG), "w") as f:
        f.write("staged=%s lines_s1=%d lines_s2=%d lora=%d faon=%d\n"
                % (STAGED, len(s1), len(s2), len(lora), len(faon)))
        f.write("\n".join((s1 + s2 + lora)[:6]) + "\n")
    if not faon:
        raise SystemExit(TAG + ": ARM VOID - no flash_attn=enabled proof")
    if not lora:
        raise SystemExit(TAG + ": ARM VOID - no 'loop lora:' activation line")
    if STAGED == "1" and (not s1 or s2):
        raise SystemExit(TAG + ": ARM VOID - STAGED=1 proof mismatch (s1=%d s2=%d)" % (len(s1), len(s2)))
    if STAGED == "2" and (not s2 or s1):
        raise SystemExit(TAG + ": ARM VOID - STAGED=2 proof mismatch (s1=%d s2=%d)" % (len(s1), len(s2)))
    if STAGED in ("legacy", "off") and (s1 or s2):
        raise SystemExit(TAG + ": ARM VOID - staged proof line in non-staged arm")

    acc = re.findall(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([0-9.]+)", blob)
    taus = [float(a[3]) for a in acc]
    out = {"tag": TAG, "staged": STAGED, "T": 3, "nmax": 3 if MTP else 0,
           "commit": "e9db1049b",
           "timings_tps": [round(v, 1) for v in vals],
           "median_tps": round(statistics.median(vals), 2) if vals else None,
           "tokens_out": toks,
           "n_accept_lines": len(acc),
           "tau_mean": round(statistics.mean(taus), 3) if taus else None,
           "tau_median": round(statistics.median(taus), 3) if taus else None,
           "tau_last": (taus[-1] if taus else None),
           "acceptances_last": [list(a) for a in acc[-3:]],
           "walls": walls,
           "proof_s1_lines": len(s1), "proof_s2_lines": len(s2)}
    print(json.dumps(out), flush=True)
    with open("%s/ws81-results.jsonl" % RES, "a") as rec:
        rec.write(json.dumps(out) + "\n")
finally:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=60)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    log.close()
print("DONE", TAG)
