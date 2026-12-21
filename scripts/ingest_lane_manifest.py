#!/usr/bin/env python3
"""Ingest a lane manifest (from /tmp/coding-bench/lane_results/{LANE}.json) into
BOTH progress.json copies (repo ledger + /tmp mirror) with the canonical schema,
then regenerate report.html.

Usage: ingest_lane_manifest.py <manifest.json> [note-text]

Canonical schema enforced here (single source of truth for generate_report.py):
  name, display, engine, gpu, model, recorded
  decode_tps  - llama-bench tg128 mean (client-side, NEVER engine counters)
  pp512       - llama-bench pp512 mean
  head        - speculative head description (REQUIRED if a head exists)
  livecodebench {pass_at_1, empty_count}
  tau2 {reward, scored_mean_all15, tasks, terms, wall_min}
  note        - str (never 'notes'; lists get joined)

Write-always rule: a row is appended/updated even if some fields are None —
speed-only lanes are legitimate. What is NOT allowed is silently dropping
measured fields.
"""
import json, sys, os, time

REPO = "/home/caimlas/llm-benchmarks/results/progress.json"
MIRROR = "/tmp/coding-bench/progress.json"
REPORT_GEN = "/home/caimlas/llm-benchmarks/scripts/generate_report.py"

def norm(row):
    # schema fixes that previous ad-hoc ingests got wrong
    if isinstance(row.get("notes"), (list, str)) and not row.get("note"):
        nt = row.pop("notes")
        row["note"] = " | ".join(nt) if isinstance(nt, list) else str(nt)
    if isinstance(row.get("note"), list):
        row["note"] = " | ".join(str(x) for x in row["note"])
    if not row.get("recorded"):
        row["recorded"] = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    # head requirement: explicit None is fine (no head), missing key is not
    if "head" not in row:
        row["head"] = None
    return row

def main():
    man_p = sys.argv[1]
    note = sys.argv[2] if len(sys.argv) > 2 else None
    man = json.load(open(man_p))
    name = man.get("name") or man.get("display")
    if not name:
        raise SystemExit("manifest has no name")
    row = {"name": name,
           "display": man.get("display", name),
           "engine": man.get("engine"),
           "gpu": man.get("gpu"),
           "model": man.get("model"),
           "recorded": man.get("recorded"),
           "decode_tps": man.get("decode_tps"),
           "pp512": man.get("pp512"),
           "head": man.get("head"),
           "livecodebench": man.get("livecodebench"),
           "tau2": man.get("tau2"),
           "note": note or man.get("note")}
    row = norm(row)
    changed = []
    for p in (REPO, MIRROR):
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        models = d.setdefault("models", [])
        idx = {m.get("name"): i for i, m in enumerate(models)}
        if name in idx:
            cur = models[idx[name]]
            # never overwrite a measured value with None
            for k, v in row.items():
                if v is not None:
                    cur[k] = v
                elif k not in cur:
                    cur[k] = None
            models[idx[name]] = norm(cur)
        else:
            models.append(row)
        json.dump(d, open(p, "w"), indent=1)
        changed.append(p)
    print("INGESTED", name, "->", changed)
    # regenerate report (best-effort: report gen needs a display env only for SVG-free mode)
    r = os.system(f"/home/caimlas/bench-venv/bin/python {REPORT_GEN} >/dev/null 2>&1")
    print("REPORT rc:", r)

if __name__ == "__main__":
    main()
