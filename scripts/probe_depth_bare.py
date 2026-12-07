#!/usr/bin/env python3
"""Bare-target decode at depth (no drafter), same protocol as speed_probe_v3.

Answers: what does PTQ1_0 do at ~33K ctx with NO speculative decoding, on the
prod instance, using the identical filler prompt the DFlash2 lanes used
("Count numbers: " + repeated UNIT). apples-to-apples for the deep leg.

usage: probe_depth.py <base_url> <label> [target_tokens]
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1].rstrip("/")
LABEL = sys.argv[2]
TARGET = int(sys.argv[3]) if len(sys.argv) > 3 else 33000
UNIT = ("The quick brown fox jumps over the lazy dog near the riverbank while "
        "the sun sets slowly on a warm evening. ")


def post(path, payload, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0


def completion(prompt, n, cache):
    d, wall = post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0.0,
                                   "cache_prompt": cache, "stream": False, "ignore_eos": True})
    return d, d.get("timings", {}), wall


out = {"label": LABEL, "base": BASE, "target_depth": TARGET}
out["health"] = json.loads(urllib.request.urlopen(BASE + "/health", timeout=10).read())

# 1. shallow, real-prose generation (identical to the drafter lanes)
sh = []
for _ in range(2):
    d, t, _ = completion("Write a long list of random animals, one per line, do not stop early:\n", 128, False)
    sh.append(round(t.get("predicted_per_second") or 0, 2))
out["shallow_tps"] = sh

# 2. calibrate filler tokens-per-unit, then build the whole prompt in one shot
d, t, _ = completion("Count numbers: " + UNIT * 50, 1, False)
ev = d.get("tokens_evaluated") or 0
tok_per_unit = max((ev - 3) / 50.0, 1.0)
units = int(TARGET / tok_per_unit)
fill = UNIT * units
out["calibration"] = {"tokens_evaluated": ev, "tok_per_unit": round(tok_per_unit, 3), "units": units}

# 3. single uncached fill request -> real prefill of the full depth
d, t, _ = completion("Count numbers: " + fill, 1, False)
out["prefill"] = {"tokens_evaluated": d.get("tokens_evaluated"),
                  "prompt_tps": round(t.get("prompt_per_second") or 0, 1)}
depth = d.get("tokens_evaluated") or 0

# 4. two decodes at that depth, cache hit
deep = []
for _ in range(2):
    d, t, _ = completion("Count numbers: " + fill, 128, True)
    deep.append({"tps": round(t.get("predicted_per_second") or 0, 2),
                 "prompt_n": d.get("timings", {}).get("prompt_n")})
out["deep_tps"] = deep
out["depth"] = depth

print(json.dumps(out, indent=1))
