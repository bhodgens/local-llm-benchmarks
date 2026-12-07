#!/usr/bin/env python3
"""ws58 analysis: compare temp-sampling arms against each other + greedy baselines.
Prints per-arm: pass (from v2 graded json), fail counts, wall count, length-cap count,
sha16 overlap with greedy baseline, and qid flips A1vsA4 / A2vsA5.
"""
import json, glob, os, sys
from collections import Counter

R = os.path.expanduser("~/llm-benchmarks/results/ws58")
QIDS = json.load(open(os.path.expanduser("~/ws25-qids.json")))

def load_jsonl(path):
    d = {}
    if not os.path.exists(path):
        return d
    for l in open(path):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("q") and r["q"] != "SESSION" and "err" not in r:
            d[r["q"]] = r
    return d

arms = {"A1-van-s42": None, "A2-T3mtp-s42": None, "A3-T2-s42": None,
        "A4-van-s43": None, "A5-T3mtp-s43": None}
greedy = {"van": load_jsonl(os.path.expanduser("~/llm-benchmarks/results/ws56van/van-stockfabi.jsonl")),
          "t3mtp": load_jsonl(os.path.expanduser("~/llm-benchmarks/results/ws55-ws55-T3pm.jsonl"))}

print("=== per-arm ===")
rows = []
for tag in arms:
    cells = load_jsonl(os.path.join(R, "ws58-%s.jsonl" % tag))
    gf = os.path.join(R, "ws58-%s-v2.json" % tag)
    graded = json.load(open(gf)) if os.path.exists(gf) else None
    n = len(cells)
    walls = [q for q, c in cells.items() if c.get("wall")]
    caps = [q for q, c in cells.items() if c.get("finish") == "length"]
    total_sec = sum(c.get("sec", 0) for c in cells.values())
    # sha16 identity vs greedy baseline
    base = greedy["t3mtp"] if "T3mtp" in tag else greedy["van"]
    same = [q for q in cells if q in base and cells[q].get("sha16") == base[q].get("sha16")]
    row = dict(tag=tag, cells=n, walls=len(walls), wall_q=walls,
               caps=len(caps), cap_q=caps, sec=round(total_sec),
               identical_sha_to_greedy=len(same), ident_q=same)
    if graded:
        row.update(pass_=graded["pass_count"], agg=graded["aggregates"],
                   nonpass={q: o for q, o in graded["per_q"].items() if o != "pass"})
    rows.append(row)
    print(json.dumps(row))

print("=== flips (pure RNG, same arm config, seed 42 vs 43) ===")
def flip(t1, t2, label):
    c1 = load_jsonl(os.path.join(R, "ws58-%s.jsonl" % t1))
    c2 = load_jsonl(os.path.join(R, "ws58-%s.jsonl" % t2))
    g1 = os.path.join(R, "ws58-%s-v2.json" % t1)
    g2 = os.path.join(R, "ws58-%s-v2.json" % t2)
    if not (os.path.exists(g1) and os.path.exists(g2)):
        print(label, "graded files missing"); return
    p1 = json.load(open(g1))["per_q"]; p2 = json.load(open(g2))["per_q"]
    same_sha = [q for q in c1 if q in c2 and c1[q].get("sha16") == c2[q].get("sha16")]
    outcome_flips = [q for q in QIDS if p1.get(q) != p2.get(q)]
    pass_flips = [q for q in QIDS if (p1.get(q) == "pass") != (p2.get(q) == "pass")]
    print(label, "identical-text qids:", len(same_sha), same_sha)
    print(label, "outcome flips:", len(outcome_flips), outcome_flips)
    print(label, "pass flips:", len(pass_flips), pass_flips)

flip("A1-van-s42", "A4-van-s43", "A1-vs-A4(van)")
flip("A2-T3mtp-s42", "A5-T3mtp-s43", "A2-vs-A5(T3mtp)")

print("=== greedy per_q for reference ===")
for name, f in [("greedy-van-s? (ws56van stockfabi)", "~/llm-benchmarks/results/ws56van/van-stockfabi-graded.json"),
                ("greedy-T3mtp (ws55)", "~/llm-benchmarks/results/ws55-ws55-T3pm-graded.json")]:
    p = os.path.expanduser(f)
    if os.path.exists(p):
        d = json.load(open(p))
        print(name, "v1-format per_q True-count:", sum(1 for v in d.get("per_q", {}).values() if v in (True, "pass")))
