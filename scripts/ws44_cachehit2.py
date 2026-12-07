#!/usr/bin/env python3
"""WS44 gate (f2): force a prompt-cache RESTORE to fire on the final build.
1) full 1873_A request (clean, long generation ends naturally -> slot keeps ~2000+ tokens)
2) same messages + one extra user turn -> LCP >= f_keep 0.25 -> found better prompt ->
   llama_state_seq_set_data_ext host-io restore executes (scrubber path).
Checks: restore fires in log, scrub count (expect 0 for clean state), outputs sane.
"""
import json, os, re, signal, subprocess, time, urllib.request, hashlib

BIN = "/home/caimlas/git/bhodgens-llama.cpp/build-cuda/bin/llama-server"
MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
RES = "/home/caimlas/llm-benchmarks/results"
PORT = 18154
POISON = "29067356b968f9e2"

env = dict(os.environ)
env["CUDA_VISIBLE_DEVICES"] = "0"
env["LLAMA_LOOPED_PASSES"] = "2"

log = open(os.path.join(RES, "ws44-cachehit2-server.log"), "w")
proc = subprocess.Popen([BIN, "-m", MODEL, "-ngl", "999", "-fa", "off", "-c", "8192",
    "--parallel", "1", "--temp", "0", "--jinja", "--reasoning-format", "deepseek",
    "-lv", "5", "--host", "127.0.0.1", "--port", str(PORT),
    "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
    "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"],
    stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
try:
    t0 = time.time()
    while time.time() - t0 < 420:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)
    msgs = json.load(open("/home/caimlas/ws32-prompts/lcb_msgs.json"))
    def call(m, cap):
        body = {"messages": m, "max_tokens": cap, "temperature": 0,
                "cache_prompt": True, "stream": False}
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT)
        req.add_header("Content-Type", "application/json")
        ts = time.time()
        r = json.loads(urllib.request.urlopen(req, json.dumps(body).encode(), timeout=1800).read().decode())
        ch = r["choices"][0]; mm = ch["message"]
        txt = (mm.get("reasoning_content") or "") + "||" + (mm.get("content") or "")
        rep = re.search(r"(.)\1{40,}", txt)
        sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
        return {"finish": ch.get("finish_reason"), "prompt_n": r.get("timings", {}).get("prompt_n"),
                "wall": rep.group(1) if rep else "", "pos": (rep.start() if rep else -1),
                "sha16": sha, "poison": sha == POISON, "sec": round(time.time()-ts, 1)}
    r1 = call(msgs["1873_A"], 4096)
    print("REQ1 1873_A:", json.dumps(r1), flush=True)
    m2 = list(msgs["1873_A"]) + [{"role": "user", "content": "Summarize your answer above in one sentence."}]
    r2 = call(m2, 256)
    print("REQ2 1873_A+tail:", json.dumps(r2), flush=True)
finally:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM); proc.wait(timeout=90)
    except Exception:
        try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception: pass
    log.close()
txt = open(os.path.join(RES, "ws44-cachehit2-server.log")).read()
print("found-better-prompt:", len(re.findall(r"found better prompt", txt)), flush=True)
print("scrubbed:", len(re.findall(r"scrubbed", txt)), flush=True)
print("sanitized(ws40):", len(re.findall(r"sanitized", txt)), flush=True)
print("CACHEHIT2 DONE", flush=True)
