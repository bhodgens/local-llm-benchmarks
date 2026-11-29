#!/usr/bin/env python3
"""Lane 3: borg iGPU, DFlash2 + LoRA. Runs as root on borg.
Stops prod, serves scratch :8454, probes, restores prod, verifies."""
import json, os, subprocess, sys, time, urllib.request

BIN = "/root/prism-llama-b12232/llama-server"
LIB = "/root/prism-llama-b12232"
MODEL = "/root/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
DRAFT = "/root/bench25/bonsai25-adapted-Q4K-Q6K.gguf"
LORA = "/root/bench25/uncensored-lora.gguf"
PORT = 8454
PROBE = "/root/bench25/speed_probe_v3.py"
LOG = f"/root/bench25/lane3_server_{int(time.time())}.log"
OUT = {"lane": "lane3_borg_igpu_dflash_lora", "log": LOG}

def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)

def mem_avail_gb():
    out = sh("free -g | sed -n 2p").stdout.split()
    return int(out[6])

def prod(verb):
    sh(f"systemctl {verb} bonsai25-ptq1-borg")

p = None
try:
    OUT["mem_before_stop"] = mem_avail_gb()
    prod("stop"); time.sleep(6)
    OUT["mem_after_stop"] = mem_avail_gb()
    if OUT["mem_after_stop"] < 15:
        OUT["abort"] = f"insufficient RAM headroom ({OUT['mem_after_stop']} GB avail after prod stop)"
    else:
        env = dict(os.environ, HIP_VISIBLE_DEVICES="1", LD_LIBRARY_PATH=LIB,
                   GGML_CUDA_NO_PEER_COPY="ON")
        args = [BIN, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
                "-fa", "on", "-ngl", "999", "-c", "65536", "-np", "1",
                "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
                "--jinja", "--reasoning", "off", "--reasoning-format", "deepseek",
                "--no-webui", "-ngld", "999", "--model-draft", DRAFT,
                "--spec-type", "draft-dflash", "--spec-draft-n-max", "7",
                "--spec-draft-p-min", "0", "--metrics",
                "--lora-scaled", f"{LORA}:1.25"]
        lf = open(LOG, "w", buffering=1)
        lf.write("# " + " ".join(args) + "\n")
        p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, env=env)
        up = False
        for _ in range(240):
            if p.poll() is not None: break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3); up = True; break
            except Exception: time.sleep(4)
        OUT["server_up"] = up
        if up:
            r = subprocess.run([sys.executable, PROBE, str(PORT)], capture_output=True, text=True, timeout=2400)
            OUT["probe"] = r.stdout or r.stderr[-500:]
            benv = dict(os.environ, HIP_VISIBLE_DEVICES="1", LD_LIBRARY_PATH=LIB, GGML_CUDA_NO_PEER_COPY="ON")
            b = subprocess.run([f"{LIB}/llama-bench","-m",MODEL,"-ngl","999","-fa","on","-p","512,8192","-n","128","-r","1"],
                capture_output=True, text=True, timeout=2400, env=benv)
            b = type("R",(),{"stdout":b.stdout,"stderr":b.stderr})()
            OUT["bench"] = b.stdout[-700:]
        else:
            OUT["error_tail"] = open(LOG, errors="ignore").read()[-700:]
finally:
    if p and p.poll() is None:
        p.terminate(); time.sleep(6)
        if p.poll() is None: p.kill()
    prod("start")
    ok = False
    for _ in range(60):
        try:
            d = json.load(urllib.request.urlopen("http://127.0.0.1:8453/health", timeout=3))
            if d.get("status") == "ok": ok = True; break
        except Exception: time.sleep(5)
    OUT["prod_health_ok"] = ok
    if ok:
        body = json.dumps({"model": "bonsai-2.5-27b", "messages": [
            {"role": "user", "content": "Reply with exactly: OK"}], "max_tokens": 8, "temperature": 0.0}).encode()
        try:
            req = urllib.request.Request("http://127.0.0.1:8453/v1/chat/completions",
                data=body, headers={"Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=120))
            OUT["prod_completion"] = (d["choices"][0]["message"].get("content") or "")[:40]
        except Exception as e:
            OUT["prod_completion"] = f"ERROR {e}"
    OUT["mem_final"] = mem_avail_gb()
print(json.dumps(OUT, indent=1))
