#!/usr/bin/env python3
"""PHOTON tok/s probe harness (no LCB/tau2 this round).

For each lane: launch engine, measure prefill tok/s at 12K/131K/262K prompts
(fresh, cache-cleared where supported) + decode tok/s, and report max stable
ctx per lane. Prints PREFLOW/DECODE/MAXCTX lines for collection.
"""
import json, os, subprocess, sys, time, urllib.request as ur

ENGINE = os.environ.get("PHOTON_ENGINE", "")       # binary, or "python -m serve.server"-style multi-token
ARGS   = json.loads(os.environ["PHOTON_ARGS"])     # full argv after binary
PORT   = int(os.environ.get("PHOTON_PORT", "18110"))
CTXS   = [int(x) for x in os.environ.get("PHOTON_CTXS", "16384,140000,270000").split(",")]
LOG    = os.environ.get("PHOTON_LOG", f"/tmp/photon_probe_{PORT}.log")
HCLEAR = os.environ.get("PHOTON_HCLEAR", "")       # optional endpoint to wipe prefix cache
CWD    = os.environ.get("PHOTON_CWD") or None     # server working dir

def health():
    try:
        return json.load(ur.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)).get("status") == "ok"
    except Exception:
        return False

def main():
    env = dict(os.environ)
    lf = open(LOG, "w")
    import shlex
    argv = shlex.split(ENGINE)
    p = subprocess.Popen(argv + ARGS + ["--port", str(PORT), "--host", "127.0.0.1"],
                         stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=CWD)
    t0 = time.time()
    while time.time() - t0 < 1800:
        if p.poll() is not None:
            print(f"SERVER_DIED rc={p.returncode} see {LOG}", flush=True)
            sys.exit(1)
        if health():
            break
        time.sleep(3)
    else:
        p.terminate(); print("SERVER_TIMEOUT", flush=True); sys.exit(1)
    print(f"UP after {time.time()-t0:.0f}s", flush=True)

    import random
    rng = random.Random(42)
    words = ["alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
             "lima mike november oscar papa quebec romeo sierra tango uniform victor "
             "whiskey xray yankee zulu"].split()
    for ctx in CTXS:
        # prompt ~ctx tokens of pseudo-random filler + needle question
        n = max(1, int(ctx * 0.92))
        body_text = " ".join(rng.choice(words) for _ in range(min(n, 200000)))
        while len(body_text.split()) < n and len(body_text) < 40 * 1024 * 1024:
            body_text += " " + body_text[: len(body_text) // 2]
        prompt = (f"Repeat exactly the last three words I say. {body_text} "
                  f"ENDMARK zulu yankee xray")[: ctx * 6]
        if HCLEAR:
            try: ur.urlopen(f"http://127.0.0.1:{PORT}/{HCLEAR}", timeout=10).read()
            except Exception: pass
        req_body = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompt}],
                               "max_tokens": 32, "temperature": 0.0}).encode()
        req = ur.Request(f"http://127.0.0.1:{PORT}/chat/completions", req_body,
                         {"Content-Type": "application/json"})
        t1 = time.time()
        try:
            d = json.load(ur.urlopen(req, timeout=1800))
        except Exception as e:
            print(f"PREFLOW ctx={ctx} FAILED {e}", flush=True)
            continue
        pre = d["usage"].get("prompt_tokens", n)
        # rough split: time first token via a tiny second probe is engine-dependent;
        # report combined throughput + counts (collectors compute prefill from timings file)
        el = time.time() - t1
        ct = d["usage"].get("completion_tokens", 32)
        print(f"PREFLOW ctx={ctx} ptok={pre} ctok={ct} total_s={el:.1f} tps={(pre+ct)/el:.0f}", flush=True)
        # authoritative numbers: the engine's own slot print_timing lines
        try:
            txt = open(LOG, errors="ignore").read()
            for line in txt.splitlines()[::-1]:
                if "prompt eval time" in line and "tokens per second" in line:
                    print("  prefill:", line.strip(), flush=True)
                    break
            for line in txt.splitlines()[::-1]:
                if "eval time =" in line and "prompt" not in line:
                    print("  decode:", line.strip(), flush=True)
                    break
        except Exception:
            pass
    p.terminate()
    try: p.wait(30)
    except Exception: p.kill()
    print("PROBE_DONE", flush=True)

if __name__ == "__main__":
    main()
