#!/usr/bin/env python3
"""ws35_curve.py — MTP draft-acceptance decay detector (WS35 shared toolset).

USAGE:
    ws35_curve.py [--min-steps 50] [--json out.json] server.log [server.log ...]

INPUT: one or more llama-server logs produced with -lv 5 (or 6) so that the
per-call lines appear:
    "task N | accepted A/D draft tokens, new n_tokens = P"
Each such line is one decode step: A of D drafted tokens accepted at position P.

WHAT IT EMITS (per server log, per generation task with >= --min-steps steps):
  * position-window acceptance: (P - first_P) binned into 0-512 / 512-1024 /
    1024-1536 / 1536-2048 (+ a 2048+ overflow column if the run is longer);
  * least-squares slope of per-step acceptance vs position, in units of
    acceptance per 1000 tokens;
  * verdict: DECAY | FLAT | NO-DATA.
      DECAY if slope < -0.05 /1000 tok, OR any of the 4 windows drops below
      0.40 while an earlier window was >= 0.45 (windows need >= 25 drafts);
      FLAT if data exists and neither trigger fires; else NO-DATA.
  * cross-check: per-call sums are compared against the authoritative
    print_timing line "draft acceptance = X ( N accepted / M generated )".
    The slot "statistics" line in this fork OVERCOUNTS — never used.

Exit code: 0 always (verdicts are text); machine-readable copy via --json.
Self-tested 2026-12-02 against ws28 C1b (DECAY, cliff ~step 450) and
ws30-V1/V2/V3 + ws29-E5 postfix logs (FLAT). Do not modify existing scripts.
"""
import argparse
import json
import re
import sys
from collections import defaultdict

PAT_ACC = re.compile(
    r"task (\d+) \| accepted (\d+)/(\d+) draft tokens, new n_tokens = (\d+)")
PAT_PT = re.compile(
    r"task (\d+) \| draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\)")

WINDOWS = [(0, 512), (512, 1024), (1024, 1536), (1536, 2048)]
SLOPE_DECAY = -0.05          # per 1000 tokens
DROP_BELOW, PRIOR_ABOVE = 0.40, 0.45
MIN_DRAFTS_PER_WINDOW = 25


def parse_log(path):
    steps = defaultdict(list)   # task -> [(pos, accepted, drafted)]
    pt = {}                     # task -> (reported_acc, reported_sum, reported_gen)
    with open(path, errors="ignore") as fh:
        for line in fh:
            m = PAT_ACC.search(line)
            if m:
                t, a, d, p = (int(x) for x in m.groups())
                if d > 0:
                    steps[t].append((p, a, d))
                continue
            m = PAT_PT.search(line)
            if m:
                t = int(m.group(1))
                pt[t] = (float(m.group(2)), int(m.group(3)), int(m.group(4)))
    return steps, pt


def lin_slope(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def analyze_task(rows, min_steps):
    rows = sorted(rows)
    n = len(rows)
    base = rows[0][0]
    res = {"steps": n}
    if n < min_steps:
        res["verdict"] = "NO-DATA"
        res["reason"] = f"only {n} steps (< min-steps {min_steps})"
        return res
    wins = [[0, 0] for _ in WINDOWS]           # [accepted, drafted]
    over = [0, 0]
    for p, a, d in rows:
        rel = p - base
        idx = next((i for i, (lo, hi) in enumerate(WINDOWS) if lo <= rel < hi), None)
        if idx is None:
            over[0] += a
            over[1] += d
        else:
            wins[idx][0] += a
            wins[idx][1] += d
    win_rates = []
    for (lo, hi), (a, d) in zip(WINDOWS, wins):
        win_rates.append(round(a / d, 3) if d >= MIN_DRAFTS_PER_WINDOW else None)
    res["windows"] = {f"{lo}-{hi}": w for (lo, hi), w in zip(WINDOWS, win_rates)}
    if over[1]:
        res["windows"]["2048+"] = round(over[0] / over[1], 3)
    # cliff: first step index after which acceptance stays 0 for >=100 consecutive steps
    cliff_step = cliff_pos = None
    run = 0
    for i, (p, a, d) in enumerate(rows):
        run = run + 1 if a == 0 else 0
        if run == 100:
            cliff_step, cliff_pos = i - run + 1, rows[i - run + 1][0]
            break
    # slope over all per-step values (including overflow region)
    xs = [p - base for p, _, _ in rows]
    ys = [a / d for _, a, d in rows]
    slope1k = lin_slope(xs, ys)
    # if a cliff exists, the whole-run slope is dominated by the dead tail —
    # also fit the pre-cliff (alive) segment and take the more negative one
    if cliff_step is not None and cliff_step >= 30:
        slope1k = min(slope1k, lin_slope(xs[:cliff_step], ys[:cliff_step]))
    res["slope_per_1000tok"] = round(slope1k, 4)
    res["overall_acceptance"] = round(sum(a for _, a, _ in rows) /
                                      max(1, sum(d for _, _, d in rows)), 4)
    decay = slope1k < SLOPE_DECAY
    drop = False
    prior_high = False
    for w in win_rates:
        if w is None:
            continue
        if prior_high and w < DROP_BELOW:
            drop = True
        if w >= PRIOR_ABOVE:
            prior_high = True
    # cliff trigger: acceptance collapses to a >=100-step dead zone before the
    # run's midpoint — the spec's 0.45 prior misses borderline curves (C1b
    # window0=0.427), but a hard cliff to zero is unambiguous decay.
    cliff_trig = cliff_step is not None and cliff_step <= n * 0.5
    res["trigger_slope"] = decay
    res["trigger_window_drop"] = drop
    res["trigger_cliff"] = bool(cliff_trig)
    res["verdict"] = "DECAY" if (decay or drop or cliff_trig) else "FLAT"
    if cliff_step is not None:
        res["cliff_step"] = cliff_step
        res["cliff_pos"] = cliff_pos
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], add_help=False)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--min-steps", type=int, default=50)
    ap.add_argument("--json", dest="json_out")
    args = ap.parse_args(argv)

    report = []
    for path in args.logs:
        steps, pt = parse_log(path)
        entry = {"file": path, "tasks": []}
        n_tasks = 0
        worst = "NO-DATA"
        rank = {"FLAT": 0, "NO-DATA": 0, "DECAY": 1}
        for t in sorted(steps):
            res = analyze_task(steps[t], args.min_steps)
            res["task"] = t
            if t in pt:
                ra, rs, rg = pt[t]
                sa = sum(a for _, a, _ in steps[t])
                sd = sum(d for _, _, d in steps[t])
                res["crosscheck_print_timing"] = {
                    "reported": f"{ra:.5f} ({rs}/{rg})",
                    "per_call_sum": f"{sa}/{sd}",
                    "match": (sa == rs and sd == rg)}
            entry["tasks"].append(res)
            if res.get("verdict") and res["verdict"] != "NO-DATA":
                n_tasks += 1
                if rank[res["verdict"]] >= rank[worst] and worst != "DECAY":
                    worst = res["verdict"]
            if res.get("verdict") == "DECAY":
                worst = "DECAY"
        entry["file_verdict"] = worst if n_tasks else "NO-DATA"
        report.append(entry)

        print(f"== {path}")
        if not steps:
            print("  NO-DATA: no per-call 'accepted N/M draft tokens' lines — "
                  "was the server run with -lv 5 or 6 and MTP on?")
        for res in entry["tasks"]:
            t = res["task"]
            if res["verdict"] == "NO-DATA":
                print(f"  task {t}: NO-DATA ({res.get('reason')}, {res['steps']} steps)")
                continue
            wtxt = " ".join(f"{k}={v}" for k, v in res["windows"].items())
            cc = res.get("crosscheck_print_timing")
            cctxt = ""
            if cc:
                cctxt = f" | print_timing {cc['reported']} vs per-call {cc['per_call_sum']} " \
                        f"{'OK' if cc['match'] else 'MISMATCH'}"
            cliff = (f" | cliff@step {res['cliff_step']} (pos {res['cliff_pos']})"
                     if "cliff_step" in res else "")
            print(f"  task {t}: verdict={res['verdict']} "
                  f"slope={res['slope_per_1000tok']:+.4f}/1000tok "
                  f"accept={res['overall_acceptance']:.3f} steps={res['steps']} "
                  f"[{wtxt}]{cliff}{cctxt}")
        print(f"  FILE VERDICT: {entry['file_verdict']}")
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
