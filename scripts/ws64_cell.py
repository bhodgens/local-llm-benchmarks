#!/usr/bin/env python3
"""WS64: staged-MTP A/B cell (issue #21 LLAMA_MTP_STAGED on-vs-off).

Per arm: fresh llama-server on the ws64 build, fixed prompt (long_1):
  - tg leg: 256-tok greedy x3, median t/s (ws32_speed.py method)
  - curve leg: 1x 1024-tok greedy, same server, for ws35_curve acceptance
Server log kept (-lv 5) for acceptance parsing + staged proof line.
FA policy: T=1 on, T>=2 off. BI=1 always. LoRAs live (post-#19 default).
Proof doctrine: the staged line fires at first DRAFT decode, so proof is
checked AFTER the legs; a VOID arm does not write the jsonl result line.
usage: ws64_cell.py <port> <tag> <T:2|3> <mtp:on|off> <staged:on|off|na>
"""
import json, os, re, signal, statistics, subprocess, sys, time, urllib.request

PORT = int(sys.argv[1])
TAG = sys.argv[2]
T = sys.argv[3]
MTP = sys.argv[4] == "on"
STAGED = sys.argv[5]  # on | off | na (na = mtp off, knob unset)

BIN = "/home/caimlas/git/ws64-eval/build/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results/ws64"
BASE = "http://127.0.0.1:%d" % PORT
PROMPT = open("/home/caimlas/ws28-prompts/long_1.txt").read()
LOGP = "%s/ws64-%s-server.log" % (RES, TAG)
SPEC = (["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
         "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"] if MTP else [])
FA = "on" if T == "1" else "off"

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = T
env["GGML_CUDA_BATCH_INVARIANT"] = "1"
if STAGED == "off":
    env["LLAMA_MTP_STAGED"] = "0"
else:
    env.pop("LLAMA_MTP_STAGED", None)  # on/na = default (staged route when MTP)

def http(path, data=None, timeout=1800):
    req = urllib.request.Request(BASE + path)
    body = json.dumps(data).encode() if data is not None else None
    if body:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read().decode()

os.makedirs(RES, exist_ok=True)
log = open(LOGP, "w")
args = [BIN, "-m", MODEL, "-ngl", "999", "-fa", FA, "-c", "8192",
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

    # /health answers before the model finishes loading in this fork (gen then
    # 503s 'Loading model'); gate on the log line instead
    t1 = time.time()
    while time.time() - t1 < 300:
        if "model loaded" in open(LOGP, errors="ignore").read():
            break
        if proc.poll() is not None:
            raise SystemExit(TAG + ": server died during load")
        time.sleep(3)
    else:
        raise SystemExit(TAG + ": model never finished loading")

    vals = []
    walls = 0
    for rep in range(3):  # tg leg
        body = {"messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": 256, "temperature": 0,
                "cache_prompt": False, "stream": False}
        r = json.loads(http("/v1/chat/completions", body))
        m = r["choices"][0]["message"]
        txt = (m.get("reasoning_content") or "") + (m.get("content") or "")
        if re.search(r"(.)\1{40,}", txt):
            walls += 1
        t = r.get("timings") or {}
        if t.get("predicted_ms"):
            vals.append(r.get("usage", {}).get("completion_tokens", 0) /
                        (t["predicted_ms"] / 1000))

    # curve leg: one long greedy gen on the same server
    body = {"messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 1024, "temperature": 0,
            "cache_prompt": False, "stream": False}
    rc = json.loads(http("/v1/chat/completions", body))
    curve_tok = rc.get("usage", {}).get("completion_tokens", 0)

    time.sleep(2)
    log.flush()
    blob = open(LOGP, errors="ignore").read()

    # ACTIVATION PROOFS (post-leg; staged line fires at first draft decode)
    staged = re.findall(r"mtp draft: staged looped hidden.*", blob)
    lora = re.findall(r"loop lora:.*", blob)
    with open("%s/ws64-%s.proof" % (RES, TAG), "w") as f:
        f.write("staged=%s mtp=%s T=%s staged_lines=%d lora_lines=%d\n"
                % (STAGED, MTP, T, len(staged), len(lora)))
        f.write("\n".join((staged + lora)[:6]) + "\n")
    if MTP and STAGED == "on" and not staged:
        raise SystemExit(TAG + ": ARM VOID - no staged proof line for staged-on arm")
    if MTP and STAGED == "off" and staged:
        raise SystemExit(TAG + ": ARM VOID - staged proof line in legacy (STAGED=0) arm")
    if MTP and not lora:
        raise SystemExit(TAG + ": ARM VOID - no 'loop lora:' activation line")

    pt = [float(x.group(1)) for x in re.finditer(
        r"\|\s+eval time =.*?([0-9.]+) tokens per second\)", blob)]
    pt = [v for v in pt if v > 0]
    out = {"tag": TAG, "T": int(T), "fa": FA, "mtp": "on" if MTP else "off",
           "staged": STAGED, "commit": "121ee65a3",
           "timings_tps": [round(v, 1) for v in vals],
           "median_tps": round(statistics.median(vals), 2) if vals else None,
           "print_timing_last4": [round(v, 1) for v in pt[-4:]],
           "curve_tokens": curve_tok, "walls": walls,
           "proof_staged_lines": len(staged), "proof_lora_lines": len(lora)}
    print(json.dumps(out), flush=True)
    with open("%s/ws64-speed.jsonl" % RES, "a") as rec:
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
