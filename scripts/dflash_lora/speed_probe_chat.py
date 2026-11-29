#!/usr/bin/env python3
"""Speed probe via chat endpoint (master-build compatible): shallow greedy 256x2,
deep ~24K decode x2, fresh 8K prefill via /v1/completions cache_probe off."""
import json, random, sys, time, urllib.request

PORT = int(sys.argv[1])
BASE = f"http://127.0.0.1:{PORT}"

def post(path, payload, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t0

UNIT = "The quick brown fox jumps over the lazy dog near the riverbank while the sun sets slowly on a warm evening. "
out = {}

# sanity via chat
try:
    dch, _ = post("/v1/chat/completions", {"messages": [
        {"role": "user", "content": "Q: What is 17 times 23? A (number only):"}],
        "max_tokens": 32, "temperature": 0.0})
    txt = (dch["choices"][0]["message"].get("content") or "").strip()
    out["sanity_raw"] = txt[:60]
    out["sanity_391"] = "391" in txt
except Exception as e:
    out["sanity_391"] = f"error: {e}"

def gen(prompt, n, cache):
    p = {"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": cache, "stream": False}
    d, wall = post("/completion", p)
    t = d.get("timings", {})
    return d, t, wall

# shallow decode x2
sh = []
for _ in range(2):
    d, t, wall = gen("Write a long list of random animals, one per line, do not stop early:\n", 256, False)
    sh.append(round(t.get("predicted_per_second") or 0, 2))
out["shallow_tps"] = sh

# deep: fill to ~24K via cached completions, decode x2
fill = ""
d, t, _ = gen("Count numbers: " + UNIT * 4, 1, True)
while True:
    fill += UNIT * 128
    d, t, _ = gen("Count numbers: " + fill, 1, True)
    if d.get("tokens_evaluated", 0) >= 24000 or len(fill) > 1800000:
        break
out["ctx_at_deep"] = d.get("tokens_evaluated")
deep = []
for _ in range(2):
    d, t, wall = gen("Count numbers: " + fill, 256, True)
    deep.append(round(t.get("predicted_per_second") or 0, 2))
out["deep_tps"] = deep

# fresh ~8K prefill
random.seed(99)
vocab = [f"zz{i:04d}" for i in range(6000)]
probe_words = " ".join(random.choice(vocab) for _ in range(512))
d, t, _ = gen(probe_words + " end", 1, False)
tpw = (d.get("tokens_evaluated", 512) - 1) / 512.0
out["tokens_per_word"] = round(tpw, 3)
target_words = int(8192 / max(tpw, 0.2))
big = " ".join(random.choice(vocab) for _ in range(target_words))
d, t, _ = gen(big + " end", 1, False)
out["prefill8k"] = {"tokens": d.get("tokens_evaluated"),
                    "tps": round(t.get("prompt_per_second") or 0, 1)}
print(json.dumps(out, indent=1))
