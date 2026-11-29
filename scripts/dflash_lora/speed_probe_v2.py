#!/usr/bin/env python3
"""Speed protocol v2: sanity, shallow decode x2, 32K-context decode x2,
fresh ~8K prefill, draft acceptance via timings + /metrics."""
import json, re, sys, time, urllib.request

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

def completion(prompt, n_predict, cache=False, ignore_eos=True):
    p = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
         "cache_prompt": cache, "stream": False, "ignore_eos": ignore_eos}
    d, wall = post("/completion", p)
    t = d.get("timings", {})
    acc["draft_n"] += t.get("draft_n") or 0
    acc["accepted"] += t.get("draft_n_accepted") or 0
    return d, t, wall

# metrics delta helper
def metrics():
    try:
        m = urllib.request.urlopen(BASE + "/metrics", timeout=5).read().decode()
        g = lambda k: float(re.search(k + r" (\d+)", m).group(1)) if re.search(k + r" (\d+)", m) else 0
        return {"drafts": g("spec_decode_num_drafts_total"),
                "dtok": g("spec_decode_num_draft_tokens_total"),
                "atok": g("spec_decode_num_accepted_tokens_total")}
    except Exception:
        return None

# 1. sanity
dch, _ = post("/v1/chat/completions", {"messages": [
    {"role": "user", "content": "Q: What is 17 times 23? A (number only):"}],
    "max_tokens": 16, "temperature": 0.0})
txt = (dch["choices"][0]["message"].get("content") or "").strip()
out["sanity_raw"] = txt[:60]
out["sanity_391"] = "391" in txt

# 2. shallow decode x2 (256 tokens, small prompt)
sh = []
for _ in range(2):
    d, t, wall = completion("Write a long list of random animals, one per line, do not stop early:\n", 256)
    sh.append(round(t.get("predicted_per_second") or 0, 2))
out["shallow_tps"] = sh

# 3. fill to ~33K prompt tokens with growing cached prompt, then decode x2 at that depth
fill = ""
d, t, _ = completion("Count numbers: " + UNIT * 4, 1, cache=True)
te0 = d.get("tokens_evaluated", 0)
while True:
    fill += UNIT * 64
    d, t, _ = completion("Count numbers: " + fill, 1, cache=True)
    if d.get("tokens_evaluated", 0) >= 33000 or len(fill) > 1500000:
        break
out["ctx_at_deep"] = d.get("tokens_evaluated")
deep = []
for _ in range(2):
    d, t, wall = completion("Count numbers: " + fill, 256, cache=True)
    deep.append(round(t.get("predicted_per_second") or 0, 2))
out["deep32k_tps"] = deep
out["deep_cache_n"] = None

# 4. fresh ~8K prefill (never cached; unique random words)
import random
random.seed(12345)
vocab = [f"w{i}" for i in range(4000)]
uniq = " ".join(random.choice(vocab) for _ in range(9000))
d, t, wall = completion(uniq, 1, cache=False)
out["prefill8k"] = {"tokens": t.get("prompt_n"), "tps": round(t.get("prompt_per_second") or 0, 1)}

# also: 8K prefill WITH drafter active but long-ish generation for spec effect, and 32K fresh prefill
m1 = metrics()
out["metrics"] = m1
out["draft_totals"] = {"draft_n": acc["draft_n"], "accepted": acc["accepted"]}
out["draft_accept_per_draft"] = (round(acc["draft_n"] / m1["drafts"], 2) if m1 and m1["drafts"] else None)
out["draft_accept_pct"] = round(100.0 * acc["accepted"] / acc["draft_n"], 2) if acc["draft_n"] else None
print(json.dumps(out, indent=1))
