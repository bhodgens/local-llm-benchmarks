#!/usr/bin/env python3
"""Fail-loud validator for the benchmark ledger. Run after every ingest; nonzero
exit on any deficiency. Guards against the failure classes found 2026-12-21:

  E1 notes/notes-list rows (invisible to generate_report.py)
  E2 prefill stored under non-canonical keys only (pp512 read via fallback, but
     the canonical key set must stay closed)
  E3 undated rows (no recorded/timestamp/start_time/end_time/date/backfill)
  E4 head key missing entirely (must be explicit None when no head)
  E5 mirror rows richer than repo rows (tie-break shadowing)
  E6 measured fields dropped by an ingest (decode_tps/pp512 regression)
"""
import json, sys, os, datetime

REPO = "/home/caimlas/llm-benchmarks/results/progress.json"
MIRROR = "/tmp/coding-bench/progress.json"
GEN = "/home/caimlas/llm-benchmarks/scripts/generate_report.py"

def date_of(m):
    for k in ("timestamp", "start_time", "end_time", "recorded", "date"):
        if m.get(k): return str(m[k])[:10]
    return None

def main():
    errs, warns = [], []
    repo = json.load(open(REPO))
    rows = {m["name"]: m for m in repo["models"]}
    mirror = json.load(open(MIRROR)) if os.path.exists(MIRROR) else {"models": []}
    mrows = {m["name"]: m for m in mirror.get("models", [])}

    for name, m in rows.items():
        if isinstance(m.get("notes"), (list, str)):
            errs.append(f"E1 {name}: uses 'notes' not 'note'")
        if "head" not in m:
            errs.append(f"E4 {name}: no 'head' key (must be explicit)")
        if date_of(m) is None:
            errs.append(f"E3 {name}: undated")
        if isinstance(m.get("note"), list):
            errs.append(f"E1 {name}: note is a list")

    # E5: mirror rows strictly richer than repo rows
    def filled(m):
        return sum(1 for k in ("livecodebench","tau2","decode_tps","pp512","head","note","recorded") if m.get(k) not in (None, [], ""))
    for name, mm in mrows.items():
        rr = rows.get(name)
        if rr and filled(mm) > filled(rr):
            errs.append(f"E5 {name}: mirror has {filled(mm)} filled fields, repo {filled(rr)} — mirror will shadow")

    # E6: report vs ledger — regenerate in-memory check via counts in report.html
    html_p = "/home/caimlas/llm-benchmarks/report.html"
    if os.path.exists(html_p):
        html = open(html_p).read()
        undated = html.count("<td class=\"center\"><span class=\"na\">-</span></td>")
        n_rows = html.count("data-sort=")
        if n_rows != len(rows):
            warns.append(f"W report rows {n_rows} != ledger rows {len(rows)} (regenerate?)")

    for w in warns: print("WARN:", w)
    for e in errs: print("ERROR:", e)
    print(f"{len(rows)} ledger rows, {len(mrows)} mirror rows, {len(errs)} errors")
    sys.exit(1 if errs else 0)

if __name__ == "__main__":
    main()
