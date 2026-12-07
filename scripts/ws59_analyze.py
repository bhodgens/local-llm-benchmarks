#!/usr/bin/env python3
"""WS59: assemble the ladder table + all required pairwise sign tests.
Run on socrates via ~/bench-venv/bin/python. Reads graded ws59-*-v2.json files,
skips missing arms, writes ws59-analysis.json + prints a report."""
import json, os, subprocess, sys

RES = "/home/caimlas/llm-benchmarks/results/ws59"
HV = "/home/caimlas/llm-benchmarks/scripts/lcb-harness"
ARMS = ["L1-van-s42", "L2-T1-s42", "L3-T2-s42", "L4-T3-s42",
        "L5-T2mtp-s42", "L6-T3mtp-s42", "L7-van-s43", "L8-T3mtp-s43"]
PAIRS = [("L1-van-s42", "L2-T1-s42", "vanilla->T1 (depth step)"),
         ("L2-T1-s42", "L3-T2-s42", "T1->T2 (depth step)"),
         ("L3-T2-s42", "L4-T3-s42", "T2->T3 (depth step)"),
         ("L4-T3-s42", "L6-T3mtp-s42", "T3 noMTP->MTP (spec effect)"),
         ("L3-T2-s42", "L5-T2mtp-s42", "T2 noMTP->MTP (spec effect)"),
         ("L1-van-s42", "L7-van-s43", "NOISE FLOOR vanilla seed42 vs 43"),
         ("L4-T3-s42", "L8-T3mtp-s43", "NOISE FLOOR T3+MTP seed42 vs 43")]

def wall_stats(tag):
    secs = []
    f = "%s/ws59-%s.jsonl" % (RES, tag)
    if not os.path.exists(f):
        return None
    for l in open(f):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if "sec" in r:
            secs.append(r["sec"])
    if not secs:
        return None
    return {"cells": len(secs), "total_min": round(sum(secs) / 60, 1),
            "mean_sec": round(sum(secs) / len(secs), 1),
            "max_sec": round(max(secs), 1)}

table = {}
for t in ARMS:
    p = "%s/ws59-%s-v2.json" % (RES, t)
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    table[t] = {"pass": d["pass_count"], "aggregates": d["aggregates"],
                "n": d["n"], "wall_stats": wall_stats(t),
                "qid_sha": d.get("qid_file_sha256", "")[:16],
                "dataset_commit": d.get("dataset_commit", "")[:9]}

print("=== WS59 per-arm v2 outcome table ===")
for t in ARMS:
    if t not in table:
        print("%-14s  (not graded yet)" % t)
        continue
    a = table[t]
    ag = a["aggregates"]
    ws = a["wall_stats"] or {}
    print("%-14s pass=%2d/%d fail_exec=%2d fail_extract=%2d wall=%2d  "
          "gen=%smin mean=%ss" % (t, a["pass"], a["n"], ag["fail_exec"],
          ag["fail_extract"], ag["wall"], ws.get("total_min", "?"),
          ws.get("mean_sec", "?")))

print("\n=== pairwise sign tests (baseline vs challenger) ===")
comps = {}
for a, b, label in PAIRS:
    if a not in table or b not in table:
        print("\n--- %s vs %s (%s): MISSING ARM ---" % (a, b, label))
        continue
    r = subprocess.run([sys.executable, HV + "/lcb_compare.py",
                        "%s/ws59-%s-v2.json" % (RES, a),
                        "%s/ws59-%s-v2.json" % (RES, b)],
                       capture_output=True, text=True)
    print("\n--- %s (%s vs %s) ---" % (label, a, b))
    print(r.stdout.strip())
    wins = losses = ties = p = None
    import re as _re
    for line in r.stdout.splitlines():
        m = _re.search(r"ties=(\d+) changed=(\d+) \(wins=(\d+) losses=(\d+)", line)
        if m:
            ties, _, wins, losses = (int(x) for x in m.groups())
        if "p (wins vs losses)" in line:
            p = float(line.split("=")[-1])
    comps["%s|%s" % (a, b)] = {"label": label, "ties": ties, "wins": wins,
                               "losses": losses, "p": p}

json.dump({"table": table, "comparisons": comps},
          open("%s/ws59-analysis.json" % RES, "w"), indent=1)
print("\nwrote", RES + "/ws59-analysis.json")
