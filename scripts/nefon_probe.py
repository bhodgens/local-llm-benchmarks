#!/usr/bin/env python3
"""nefon-serve tok/s probe: prefill + decode at escalating ctx via /v1/chat/completions."""
import json, random, sys, time, urllib.request as ur
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18310
CTXS = [16384, 131072, 262144]
rng = random.Random(42)
words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
         "lima mike november oscar papa quebec romeo sierra tango uniform victor "
         "whiskey xray yankee zulu").split()
for ctx in CTXS:
    n = max(64, int(ctx * 0.9 / 1.54))
    filler = " ".join(rng.choice(words) for _ in range(min(n, 200000)))
    while len(filler.split()) < n:
        filler += " " + filler[: len(filler) // 2]
    prompt = f"Repeat exactly: zulu yankee xray. {filler}"
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 32, "temperature": 0.0, "stream": True}).encode()
    req = ur.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
                     {"Content-Type": "application/json"})
    t1 = time.time(); first = None; pieces = 0
    try:
        with ur.urlopen(req, timeout=3600) as r:
            for line in r:
                if not line.startswith(b"data:"): continue
                if first is None: first = time.time()
                pieces += 1
    except Exception as e:
        print(f"CTX {ctx}: FAILED {e}", flush=True); continue
    el = time.time() - t1
    pre_t = (first - t1) if first else el
    dec_t = max(0.01, time.time() - first) if first else 0.01
    print(f"CTX {ctx}: wall={el:.1f}s prefill={pre_t:.1f}s pp_tok_s={(n*1.54)/max(0.01,pre_t):.0f} "
          f"decode_tok_s={max(0,pieces-1)/dec_t:.1f} pieces={pieces}", flush=True)
print("NEFON_PROBE_DONE", flush=True)
