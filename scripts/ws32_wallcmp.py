#!/usr/bin/env python3
import json, re, sys
RES = "/home/caimlas/llm-benchmarks/results"
def walls(tag):
    try:
        lines = [json.loads(l) for l in open("%s/%s-proxy.jsonl" % (RES, tag)) if l.strip()]
    except FileNotFoundError:
        return {}
    out = {}
    for r in lines:
        txt = (r.get("reasoning_text") or "") + (r.get("content") or "")
        m = re.search(r"(.)\1{40,}", txt)
        out[r["seq"]] = (r["prompt_hash"], m.group(1) if m else "", r["completion_tokens"])
    return out
for tag in sys.argv[1:]:
    w = walls(tag)
    print("%-22s n=%2d walls=%2d %s" % (tag, len(w), sum(1 for v in w.values() if v[1]),
        "".join("W" if v[1] else ("." if v[2] < 4090 else "l") for v in sorted(w.values()))))
# overlap analysis
a = walls("ws30-T2-nomtp")   # FA on
b = walls("ws32-T2-noFA")    # FA off
h2w = {}
for seq, (ph, w, n) in a.items(): h2w.setdefault(ph, [0, 0]); h2w[ph][0] += 1 if w else 0
import collections
pairs = sorted(set(list(a.keys())) )
same_order = all(a.get(s, (None,))[0] == b.get(s, (None, ))[0] for s in a)
print("same prompt order:", same_order)
faw = {s for s, v in a.items() if v[1]}
nofaw = {s for s, v in b.items() if v[1]}
print("FA-on wall seqs:", sorted(faw))
print("FA-off wall seqs:", sorted(nofaw))
