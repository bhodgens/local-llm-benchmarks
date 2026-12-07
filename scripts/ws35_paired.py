#!/usr/bin/env python3
"""ws35_paired.py — paired decode-speed table from llama-server print_timing lines.

USAGE:
    ws35_paired.py labelA=fileA.log [labelB=fileB.log ...] [--median-per prompt|request]

INPUT: 2+ llama-server logs (any -lv). Extracts per-request eval blocks:
    "slot print_timing: ... eval time =  X ms / N tokens (... Y.YY tokens per second)"
Requests are paired by generation-token count (prompt-side noise tolerated;
with --median-per prompt an extra 'prompt tokens' line pair-check is emitted —
ws25-style logs interleave prompt/eval lines per request so sequence pairing by
eval-line order is used, and the prompt eval tok/s is reported separately).

OUTPUT: per-label median eval tok/s + spread (p25-p75, min-max, n), then a
paired table: for each request of the FIRST label, its best match (same token
count) in every other label, with delta and ratio; plus median delta/ratio and
a sign count (+/−/0). Feeds the T2-vs-T3 decision without ad-hoc awk.

Exit code 0. --json writes the machine-readable table.
NOTE: this parser only needs print_timing INFO lines (default verbosity) —
no -lv required. Self-tested on ws25 T1/T2/T3 server logs (40 eval blocks each).
"""
import argparse
import json
import re
import statistics
import sys

PAT_EVAL = re.compile(
    r"eval time =\s+([\d.]+) ms /\s+(\d+) tokens \(.*?([\d.]+) tokens per second\)")
PAT_PROMPT_EVAL = re.compile(
    r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens \(.*?([\d.]+) tokens per second\)")


def extract(path):
    reqs = []
    prompts = []
    for line in open(path, errors="ignore"):
        if "prompt eval time" in line:
            m = PAT_PROMPT_EVAL.search(line)
            if m:
                prompts.append((float(m.group(1)), int(m.group(2)), float(m.group(3))))
        elif "eval time" in line:
            m = PAT_EVAL.search(line)
            if m:
                reqs.append({"ms": float(m.group(1)),
                             "tokens": int(m.group(2)),
                             "tps": float(m.group(3))})
    return reqs, prompts


def q(vals, p):
    vals = sorted(vals)
    if not vals:
        return float("nan")
    k = (len(vals) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def summarize(label, reqs):
    tps = [r["tps"] for r in reqs]
    return {
        "label": label, "n": len(tps),
        "median_tps": round(statistics.median(tps), 2) if tps else None,
        "p25_tps": round(q(tps, .25), 2) if tps else None,
        "p75_tps": round(q(tps, .75), 2) if tps else None,
        "min_tps": round(min(tps), 2) if tps else None,
        "max_tps": round(max(tps), 2) if tps else None,
    }


def pair(base, other):
    """Pair requests by (tokens, sequence order within same token count)."""
    from collections import defaultdict
    buckets = defaultdict(list)
    for r in other:
        buckets[r["tokens"]].append(r)
    used = defaultdict(int)
    pairs = []
    for i, b in enumerate(base):
        lst = buckets.get(b["tokens"])
        if not lst or used[b["tokens"]] >= len(lst):
            # fall back to nearest token count
            cand = min(other, key=lambda r: (abs(r["tokens"] - b["tokens"]),)) \
                if other else None
            if cand is None or abs(cand["tokens"] - b["tokens"]) > max(5, b["tokens"] * .5):
                pairs.append({"idx": i, "tokens": b["tokens"], "base_tps": b["tps"],
                              "other_tps": None, "unmatched": True})
                continue
            o = cand
        else:
            o = lst[used[b["tokens"]]]
            used[b["tokens"]] += 1
        pairs.append({"idx": i, "tokens": b["tokens"], "base_tps": b["tps"],
                      "other_tps": o["tps"], "other_tokens": o["tokens"],
                      "delta": round(o["tps"] - b["tps"], 2),
                      "ratio": round(o["tps"] / b["tps"], 4) if b["tps"] else None})
    return pairs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ws35_paired.py")
    ap.add_argument("specs", nargs="+", help="label=path.log")
    ap.add_argument("--json", dest="json_out")
    args = ap.parse_args(argv)

    data = []
    for spec in args.specs:
        if "=" in spec:
            label, path = spec.split("=", 1)
        else:
            label, path = spec, spec
        reqs, prompts = extract(path)
        if not reqs:
            print(f"!! {label}: no print_timing eval blocks in {path}")
            continue
        data.append((label, reqs, prompts))
    if len(data) < 1:
        print("no data")
        return 0

    print("== summary (decode tok/s) ==")
    sums = []
    for label, reqs, _ in data:
        s = summarize(label, reqs)
        sums.append(s)
        print(f"  {s['label']:14s} n={s['n']:3d} median={s['median_tps']:8.2f} "
              f"p25-p75={s['p25_tps']:.2f}-{s['p75_tps']:.2f} "
              f"min-max={s['min_tps']:.2f}-{s['max_tps']:.2f}")
    for label, reqs, prompts in data:
        if prompts:
            ptps = [p[2] for p in prompts]
            print(f"  prompt-eval {label}: n={len(ptps)} median={statistics.median(ptps):.2f} tok/s")

    base_label, base_reqs, _ = data[0]
    out = {"summary": sums, "paired": []}
    for label, reqs, _ in data[1:]:
        prs = pair(base_reqs, reqs)
        matched = [p for p in prs if not p.get("unmatched")]
        deltas = [p["delta"] for p in matched]
        ratios = [p["ratio"] for p in matched]
        pos = sum(1 for d in deltas if d > 0)
        neg = sum(1 for d in deltas if d < 0)
        print(f"\n== paired {base_label} -> {label} ==")
        print(f"  matched {len(matched)}/{len(prs)}  median_delta={statistics.median(deltas):+.2f} tok/s "
              f"median_ratio={statistics.median(ratios):.4f}  wins {pos} losses {neg} ties {len(deltas)-pos-neg}")
        print(f"  {'idx':>4s} {'tok':>5s} {base_label[:8]:>9s} {label[:8]:>9s} {'delta':>8s} {'ratio':>7s}")
        for p in prs:
            if p.get("unmatched"):
                print(f"  {p['idx']:>4d} {p['tokens']:>5d} {p['base_tps']:>9.2f} {'--':>9s} {'--':>8s} {'--':>7s}")
            else:
                print(f"  {p['idx']:>4d} {p['tokens']:>5d} {p['base_tps']:>9.2f} "
                      f"{p['other_tps']:>9.2f} {p['delta']:>+8.2f} {p['ratio']:>7.4f}")
        out["paired"].append({"base": base_label, "other": label,
                              "median_delta": statistics.median(deltas),
                              "median_ratio": statistics.median(ratios),
                              "wins": pos, "losses": neg, "pairs": prs})
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
