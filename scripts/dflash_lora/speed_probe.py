#!/usr/bin/env python3
"""Speed protocol for DFlash2(+LoRA) lanes: sanity, shallow decode x2,
32K fill + deep decode x2, fresh ~8K prefill, draft acceptance totals."""
import json, sys, time, urllib.request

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
draft_acc = {"draft_n": 0, "draft_n_accepted": 0}

def completion(prompt, n_predict, cache=False):
    p = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
         "cache_prompt": cache, "stream": False}
    d, _ = post("/completion", p)
    t = d.get("timings", {})
    draft_acc["draft_n"] += t.get("draft_n") or 0
    draft_acc["draft_n_accepted"] += t.get("draft_n_accepted") or 0
    return d

# 1. sanity (chat)
dch, _ = post("/v1/chat/completions", {"messages": [
    {"role": "user", "content": "Q: What is 17 times 23? A (number only):"}],
    "max_tokens": 16, "temperature": 0.0})
txt = (dch["choices"][0]["message"].get("content") or "").strip()
out["sanity_raw"] = txt[:60]
out["sanity_391"] = "391" in txt

# 2. shallow decode x2: 256 tokens greedy
def tps_pred(d):
    t = d.get("timings", {})
    v = t.get("predicted_per_second")
    if v: return v
    pk = t.get("predict_ms") or 0
    return len(d.get("tokens", [])) / (pk / 1000) if pk else 0

sh = []
for _ in range(2):
    d = completion("Write a long list of random animals one per line:\n", 256, cache=False)
    sh.append(round(tps_pred(d), 2))
out["shallow_tps"] = sh

# 3. fill to 32K with growing cached prompt
fill = ""
d = completion("Count numbers: " + UNIT * 4, 1, cache=True)
first = d.get("tokens_evaluated", 0)
blocks = 4
while True:
    fill += UNIT * 64
    blocks += 64
    d = completion("Count numbers: " + fill, 1, cache=True)
    if d.get("tokens_evaluated", 0) >= 32768 or len(fill) > 900000:
        break
out["fill_tokens"] = d.get("tokens_evaluated")
out["tok_per_block64"] = round((d.get("tokens_evaluated") - first) / (blocks - 4), 2)

# decode at depth x2 (prompt fully cached)
deep = []
for _ in range(2):
    d = completion("Count numbers: " + fill, 256, cache=True)
    deep.append(round(tps_pred(d), 2))
out["deep32k_tps"] = deep

# 4. fresh ~8K prefill: unique text never cached
uniq = "".join(f"{i}-token alpha{time.time_ns() % 1000} bravo charlie delta echo " for i in range(1100))
d = completion(uniq, 1, cache=False)
t = d.get("timings", {})
pt8 = d.get("tokens_evaluated", 0)
out["prefill8k"] = {"tokens": pt8, "tps": round(t.get("prompt_per_second") or 0, 1) or None}

out["draft_totals"] = draft_acc
out["draft_accept_pct"] = round(100.0 * draft_acc["draft_n_accepted"] / draft_acc["draft_n"], 2) if draft_acc["draft_n"] else None
print(json.dumps(out, indent=1))
