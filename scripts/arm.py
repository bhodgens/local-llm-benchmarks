#!/usr/bin/env python3
"""Robust single-shot arm: fork server, health-wait, query, write result file, terminate."""
import json, os, subprocess, sys, time, urllib.request, re

def run_arm(tag, BIN, PASSES, GPU, PORT, prompt, flags, extra_env=None, mtp=False):
    MODEL = "/home/caimlas/models/looped-omega0-vendorhead.gguf"
    BASE = "http://127.0.0.1:%d" % PORT
    res = "/home/caimlas/llm-benchmarks/results/loopmatrix"
    outfile = "/tmp/arm-%s.out" % tag
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = GPU
    env["LLAMA_LOOPED_PASSES"] = PASSES
    env["LLAMA_LOOPED_DISABLE_LORA"] = "1"
    if extra_env:
        env.update(extra_env)
    cmd = [BIN, "-m", MODEL, "-ngl", "999"] + flags.split() + ["-c", "16384",
           "--parallel", "1", "--jinja", "-lv", "2", "--metrics",
           "--host", "127.0.0.1", "--port", str(PORT)]
    if mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                "--spec-draft-n-min", "0", "--spec-draft-p-min", "0.1"]
    logf = "%s/arm-%s.log" % (res, tag)
    srv = subprocess.Popen(cmd, env=env, stdout=open(logf, "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            if srv.poll() is not None:
                open(outfile, "w").write("SERVER_EXITED rc=%s\n" % srv.returncode); return
            try:
                with urllib.request.urlopen(BASE + "/health", timeout=3) as r:
                    if r.status == 200: break
            except Exception:
                pass
            time.sleep(1)
        for _ in range(300):
            try:
                req = urllib.request.Request(BASE + "/health")
                with urllib.request.urlopen(req, timeout=3) as r:
                    if r.status == 200: break
            except Exception: time.sleep(1)
        body = {"messages":[{"role":"user","content":prompt}],
                "max_tokens":128,"seed":42,"temperature":0.0,"stream":False,"cache_prompt":False}
        req = urllib.request.Request(BASE + "/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            j = json.loads(r.read().decode())
        msg = j["choices"][0]["message"]
        raw = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
        m = re.search(r"(.)\1{40,}", raw)
        fin = j["choices"][0].get("finish_reason")
        open(outfile,"w").write("TAG:%s\nWALL:%s@%s\nFINISH:%s\nUSAGE:%s\nSAMPLE:%s\n"
                                % (tag, m.group(1) if m else "NONE", m.start() if m else -1,
                                   fin, j.get("usage"), raw[:400]))
        # mtp acceptance
        if mtp:
            spec = j.get("speculative")
            open(outfile,"a").write("SPEC:%s\n" % json.dumps(spec)[:400])
    except Exception as ex:
        open(outfile,"w").write("EXC:%s\n" % ex)
    finally:
        srv.terminate()
        try: srv.wait(timeout=20)
        except Exception: srv.kill()

if __name__ == "__main__":
    run_arm(*sys.argv[1:])
