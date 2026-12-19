#!/usr/bin/env python3
"""Collect the V100 dormant-switch sweep logs into the matrix JSON.
Reads ~/.gpu-jobd/logs/<id>.log for the submitted job ids (tag mapping via
SWEEP_TAG_DONE line) and emits results/v100-switch-sweep/matrix.json with
per-tag pp/decode at 512/12288/131072/262144 + SPEED short-decode, and deltas
vs baseline.
usage: collect_v100_switch_matrix.py <out-dir> <jobid:tag ...>   (or --auto)
"""
import json, os, re, sys, glob

OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/caimlas/llm-benchmarks/results/v100-switch-sweep"
rows = {}
for lp in sorted(glob.glob(os.path.expanduser("~/.gpu-jobd/logs/*.log"))):
    txt = open(lp, errors="ignore").read()
    m = re.search(r"SWEEP_TAG_DONE (\S+) env=(\{.*\}) port", txt)
    if not m:
        continue
    tag, env = m.group(1), m.group(2)
    if "QUALITY" in txt and "BYTEEQ" in txt:   # quality logs handled separately
        pass
    rec = {"job": os.path.basename(lp).split(".")[0], "env": env, "rungs": {}, "speed_short": None}
    for mm in re.finditer(r"STREAMCTX ctx=(\d+) ptok=(\d+) pp_tok_s=(\d+) decode_tok_s=([\d.]+) prefill_s=([\d.]+)", txt):
        rec["rungs"][int(mm.group(1))] = {
            "ptok": int(mm.group(2)), "pp": int(mm.group(3)),
            "dec": float(mm.group(4)), "prefill_s": float(mm.group(5))}
    sp = re.findall(r"SPEED run1: ([\d.]+) t/s", txt)
    if sp:
        rec["speed_short"] = float(sp[-1])
    rows[tag] = rec

base = rows.get("baseline")
mat = {"generated": "auto by collect_v100_switch_matrix.py", "baseline": base, "arms": {}}
for tag, rec in rows.items():
    if tag == "baseline":
        continue
    d = {}
    for ctx, v in rec["rungs"].items():
        b = (base or {}).get("rungs", {}).get(str(ctx)) or (base or {}).get("rungs", {}).get(ctx)
        pp_pct = round(100 * (v["pp"] / b["pp"] - 1), 1) if b else None
        dec_pct = round(100 * (v["dec"] / b["dec"] - 1), 1) if b else None
        d[str(ctx)] = {"pp": v["pp"], "dec": v["dec"], "pp_delta_pct": pp_pct, "dec_delta_pct": dec_pct}
    mat["arms"][tag] = {"env": rec["env"], "job": rec["job"], "rungs": d,
                        "speed_short": rec["speed_short"]}
os.makedirs(OUT, exist_ok=True)
json.dump(mat, open(f"{OUT}/matrix.json", "w"), indent=1)
# human table
def fmt(x, w=6): return f"{x:>{w}}"
hdr = f"{'tag':<14}" + "".join(f"{str(c):>14}" for c in [512, 12288, 131072, 262144]) + f"{'short':>8}"
lines = [hdr]
def brow(tag, rec, delta=False):
    out = f"{tag:<14}"
    for c in [512, 12288, 131072, 262144]:
        v = (rec.get("rungs") or {}).get(c) or (rec.get("rungs") or {}).get(str(c))
        if not v: out += f"{'-':>14}"; continue
        if delta and base and c in (base.get("rungs") or {}):
            b = base["rungs"][c]
            out += f"{v['pp']}/{100*(v['pp']/b['pp']-1):+.0f}%"[:13].rjust(14)
        else:
            out += f"{v['pp']}".rjust(14)
    out += fmt(rec.get("speed_short"), 8)
    return out
if base: lines.append(brow("baseline", base))
for tag, a in sorted(mat["arms"].items()):
    lines.append(brow(tag, a, delta=True))
open(f"{OUT}/matrix.txt", "w").write("\n".join(lines) + "\n(pp values; deltas vs baseline. decode in matrix.json)")
print("\n".join(lines))
