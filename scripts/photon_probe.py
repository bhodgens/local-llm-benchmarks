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
MODELID = os.environ.get("PHOTON_MODELID", "x")   # qwengine 404s on unknown model ids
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
                         stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=CWD,
                         stdin=subprocess.DEVNULL)
    try:
        run(p)
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
        print("PROBE_TORNDOWN", flush=True)

def run(p):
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
    # arm-state proof: dump full /health (strata exposes photon_health fields,
    # bel-server exposes dflash2_enabled, q4f exposes mode). Engine logs may not
    # print any load banner -> /health is the authoritative per-run arm evidence.
    try:
        h = json.load(ur.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5))
        line = "HEALTH " + json.dumps(h, sort_keys=True)[:600]
        print(line, flush=True)
        hp = os.environ.get("PHOTON_HEALTH_OUT")
        if hp:
            open(hp, "w").write(json.dumps(h, indent=1))
    except Exception as e:
        print(f"HEALTH_FAIL {e}", flush=True)

    import random
    rng = random.Random(42)
    words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
             "lima mike november oscar papa quebec romeo sierra tango uniform victor "
             "whiskey xray yankee zulu").split()
    # measured ~1.54 tokens/word on these packs; size in words to hit ctx TOKENS
    TPS_PER_WORD = 1.54
    def make_prompt(target_tokens):
        n = max(64, int(target_tokens / TPS_PER_WORD))
        filler = " ".join(rng.choice(words) for _ in range(min(n, 262144)))
        while len(filler.split()) < n:
            filler += " " + filler[: len(filler) // 2]
        return f"Repeat exactly the last words: zulu yankee xray. {filler}"
    # house short-decode leg: 512-token gen on a tiny prompt, 2 reps.
    # Verify usage.completion_tokens against actual returned content — speculative
    # engines have been seen to report batched/draft tokens in usage (q4f SPEED 2,428
    # vs streamed 46.7 on same run). Thinking engines batch the thinking phase
    # (Strata: 460 ctok, 72 visible chars; q4f: phase2_prefill) — disable thinking
    # where the server supports it and log real-answer wall time.
    for rep in range(2):
        body = json.dumps({"model": MODELID, "temperature": 0.0, "max_tokens": 512,
                           "chat_template_kwargs": {"enable_thinking": False},
                           "messages": [{"role": "user",
                                         "content": "Write a haiku about GPUs. Be concise."}]}).encode()
        rq = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
                        {"Content-Type": "application/json"})
        t0 = time.time()
        try:
            d = json.load(ur.urlopen(rq, timeout=600))
            el = time.time() - t0
            ct = d['usage']['completion_tokens']
            ch = (d.get('choices') or [{}])[0].get('message', {})
            content = ch.get('content') or ''
            reason = ch.get('reasoning_content') or ch.get('thinking') or ''
            print(f"SPEED run{rep}: {ct/el:.1f} t/s (usage ctok={ct} wall={el:.2f}s "
                  f"content_chars={len(content)} think_chars={len(reason)})", flush=True)
        except Exception as e:
            print(f"SPEED run{rep} FAILED {e}", flush=True)
    for ctx in CTXS:
        prompt = make_prompt(int(ctx * 0.95))
        if HCLEAR:
            try: ur.urlopen(f"http://127.0.0.1:{PORT}/{HCLEAR}", timeout=10).read()
            except Exception: pass
        # single streaming request: t(first piece) = prefill, rest = decode
        sbody = json.dumps({"model": MODELID, "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 128, "temperature": 0.0, "stream": True,
                            "stream_options": {"include_usage": True}}).encode()
        sreq = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", sbody,
                          {"Content-Type": "application/json"})
        t2 = time.time(); f2 = None; ntok = 0; pre = 0
        try:
            with ur.urlopen(sreq, timeout=2400) as rr:
                for line in rr:
                    if not line.startswith(b"data:"): continue
                    now = time.time()
                    # first TOKEN, not first SSE piece: some engines (qwengine)
                    # emit an empty role-chunk at t~0 — that's not prefill done.
                    try:
                        dd = json.loads(line[5:].strip())
                    except Exception:
                        dd = {}
                    if dd.get("usage"):
                        pre = dd["usage"].get("prompt_tokens", pre)
                    d = (dd.get("choices") or [{}])[0].get("delta") or {}
                    piece = (d.get("content") or d.get("reasoning_content")
                             or d.get("thinking") or "")
                    if piece:
                        if f2 is None: f2 = now - t2
                        ntok += 1
        except Exception as e:
            print(f"PREFLOW ctx={ctx} FAILED {e}", flush=True)
            continue
        t3 = time.time() - t2
        if not pre:
            # fallback: engine's own print_timing line in its log
            try:
                txt = open(LOG, errors="ignore").read()
                import re as _re
                ms = _re.findall(r"prompt eval time = .*?/\s*([\d,]+) tokens", txt)
                if ms:
                    pre = int(ms[-1].replace(",", ""))
                else:
                    ms = [int(x.replace(",", "")) for x in _re.findall(r"prompt:\s*([\d,]+) tokens", txt)]
                    pre = ms[-1] if ms else 0
            except Exception: pass
        if f2 is None: f2 = t3
        dec = max(0.01, t3 - f2)
        print(f"STREAMCTX ctx={ctx} ptok={pre} pp_tok_s={(pre/f2 if f2>0 else 0):.0f} "
              f"decode_tok_s={max(0,ntok-1)/dec:.1f} prefill_s={f2:.1f} (n={ntok})", flush=True)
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
    # multi-lane arm: 2 concurrent 128K requests (config runs --batch 2)
    import threading
    results = {}
    def one(i):
        prompt = make_prompt(int(CTXS[1] * 0.55)) if len(CTXS) > 1 else make_prompt(70000)
        body = json.dumps({"model": MODELID, "messages": [{"role": "user", "content": prompt}],
                           "max_tokens": 24, "temperature": 0.0}).encode()
        req = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
                         {"Content-Type": "application/json"})
        t = time.time()
        try:
            d = json.load(ur.urlopen(req, timeout=2400))
            results[i] = (time.time() - t, d["usage"].get("prompt_tokens", 0))
        except Exception as e:
            results[i] = (None, str(e)[:60])
    ts = [threading.Thread(target=one, args=(i,)) for i in range(2)]
    t0 = time.time()
    [t.start() for t in ts]; [t.join() for t in ts]
    wall = time.time() - t0
    okn = [r for r in results.values() if r[0]]
    print(f"MULTILANE2 n={len(okn)} wall={wall:.1f}s aggregate_ptok={sum(r[1] for r in okn):,}", flush=True)
    for i, r in results.items():
        print(f"  lane{i}: {r}", flush=True)
    print("PROBE_LOOPS_DONE", flush=True)

if __name__ == "__main__":
    main()
