#!/usr/bin/env python3
"""Speed protocol v3: sanity, shallow decode x2, 33K-depth decode x2,
fresh ~8K prefill (word count calibrated to tokens), draft acceptance."""
import json, re, sys, time, urllib.request, random

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18098
BASE = f"http://127.0.0.1:{PORT}"

def post(path, payload, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0

UNIT = "The quick brown fox jumps over the lazy dog near the riverbank while the sun sets slowly on a warm evening. "
out = {}
acc = {"draft_n": 0, "accepted": 0}

def completion(prompt, n_predict, cache=False):
    p = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
         "cache_prompt": cache, "stream": False, "ignore_eos": True}
    d, wall = post("/completion", p)
    t = d.get("timings", {})
    acc["draft_n"] += t.get("draft_n") or 0
    acc["accepted"] += t.get("draft_n_accepted") or 0
    return d, t, wall

# 1. sanity
try:
    dch, _ = post("/v1/chat/completions", {"messages": [
        {"role": "user", "content": "Q: What is 17 times 23? A (number only):"}],
        "max_tokens": 16, "temperature": 0.0})
    txt = (dch["choices"][0]["message"].get("content") or "").strip()
    out["sanity_raw"] = txt[:60]
    out["sanity_391"] = "391" in txt
except Exception as e:
    out["sanity_391"] = f"error: {e}"

# 2. shallow decode x2
sh = []
for _ in range(2):
    d, t, wall = completion("Write a long list of random animals, one per line, do not stop early:\n", 256)
    sh.append(round(t.get("predicted_per_second") or 0, 2))
out["shallow_tps"] = sh

# 3. fill to ~33K, decode x2 at that depth
fill = ""
d, t, _ = completion("Count numbers: " + UNIT * 4, 1, cache=True)
while True:
    fill += UNIT * 128
    d, t, _ = completion("Count numbers: " + fill, 1, cache=True)
    if d.get("tokens_evaluated", 0) >= 33000 or len(fill) > 2500000:
        break
out["ctx_at_deep"] = d.get("tokens_evaluated")
deep = []
for _ in range(2):
    d, t, wall = completion("Count numbers: " + fill, 256, cache=True)
    deep.append(round(t.get("predicted_per_second") or 0, 2))
out["deep32k_tps"] = deep

# 4. fresh ~8K prefill: calibrate unique words -> tokens with a 512-word probe
random.seed(99)
vocab = [f"zz{i:04d}" for i in range(6000)]
probe_words = " ".join(random.choice(vocab) for _ in range(512))
d, t, _ = completion(probe_words + " end", 1, cache=False)
tpw = (d.get("tokens_evaluated", 512) - 1) / 512.0
out["tokens_per_word"] = round(tpw, 3)
target_words = int(8192 / max(tpw, 0.2))
big = " ".join(random.choice(vocab) for _ in range(target_words))
d, t, _ = completion(big + " end", 1, cache=False)
out["prefill8k"] = {"tokens": d.get("tokens_evaluated"),
                    "tps": round(t.get("prompt_per_second") or 0, 1)}

out["draft_totals"] = acc
out["draft_accept_pct"] = round(100.0 * acc["accepted"] / acc["draft_n"], 2) if acc["draft_n"] else None
print(json.dumps(out, indent=1))
