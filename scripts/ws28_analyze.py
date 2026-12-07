#!/usr/bin/env python3
"""WS28 analyze: build position-decay acceptance curves from sample series."""
import json, glob, os

RES = "/home/caimlas/llm-benchmarks/results"
BUCKETS = [(0,200),(200,400),(400,600),(600,800),(800,1000),(1000,1200),(1200,1400),(1400,1600),(1600,1800),(1800,2100)]

def curve(rec):
    s = rec["samples"]
    if not s:
        return []
    prev = [0,0,0]
    out = []
    for _, ng, d, a in s:
        dd, da = d - prev[1], a - prev[2]
        prev = [ng, d, a]
        if dd > 0:
            out.append((ng, dd, da, da/dd))
    rows = []
    for lo, hi in BUCKETS:
        seg = [(dd, da) for ng, dd, da, _ in out if lo <= ng < hi]
        if seg:
            td = sum(x[0] for x in seg); ta = sum(x[1] for x in seg)
            rows.append((lo, hi, td, ta, ta/td if td else 0))
    return rows

for f in sorted(glob.glob(RES + "/ws28-C*-*.json")):
    cell = json.load(open(f))
    print("=" * 70)
    print(os.path.basename(f), "model=", os.path.basename(cell["model"]), "T=", cell["T"],
          "depth_logged=", cell["depth_logged"], "peak=", cell.get("peak_gpu_mib"), "MiB")
    for rec in cell["requests"]:
        r = rec["acc"] / rec["gen"] if rec["gen"] else -1
        pt = rec.get("usage", {}).get("prompt_tokens", "?")
        print("- req %s prompt_tok=%s final: %d/%d = %.4f err=%s" %
              (os.path.basename(rec["file"]), pt, rec["acc"], rec["gen"], r, rec["error"]))
        for lo, hi, td, ta, ratio in curve(rec):
            bar = "#" * int(ratio * 30)
            print("    %4d-%4d: %5d/%5d = %.3f %s" % (lo, hi, ta, td, ratio, bar))
