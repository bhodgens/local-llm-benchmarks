#!/usr/bin/env python3
"""WS6 analysis: budget sweep (1024/2048/4096 x T=1/2/3).

Per problem: pass/fail (LCB grader), total completion tokens, reasoning tokens
(exact, from the passive proxy's /tokenize of reasoning_content), content
tokens, stop reason (finish_reason), closing-fence state, extracted code length.

Usage: analyze.py [--keptir /home/caimlas/llm-benchmarks/results/ws6-out] [--csv ...]
"""
import argparse
import glob
import json
import os
import re
import sys

RES = "/home/caimlas/llm-benchmarks/results"

ap = argparse.ArgumentParser()
ap.add_argument("--keepdir", default=f"{RES}/ws6-out")
ap.add_argument("--csv", default=f"{RES}/ws6-results.csv")
ap.add_argument("--tags", default="", help="optional space separated tag subset")
args = ap.parse_args()


def load_tag(tag):
    d = os.path.join(args.keepdir, tag)
    if not os.path.isdir(d):
        return None, None
    ev = glob.glob(os.path.join(d, "*_eval_all.json"))
    sc = [p for p in glob.glob(os.path.join(d, "Scenario*.json")) if "_eval" not in p]
    if not ev or not sc:
        return None, None
    evd = json.load(open(ev[0]))
    scd = json.load(open(sorted(sc)[0]))
    proxy = []
    pj = os.path.join(RES, f"ws6-{tag}-proxy.jsonl")
    if os.path.exists(pj):
        for line in open(pj):
            line = line.strip()
            if line:
                proxy.append(json.loads(line))
    return {"eval": evd, "scen": scd, "proxy": proxy}, d


def fence_state(text):
    n = text.count("```")
    if n == 0:
        return "no-fence", False
    return ("closed" if n % 2 == 0 else "unterminated"), n % 2 == 0


def match_proxy(out_text, proxy, idx):
    """Align a proxy record to a problem by requiring its content to be the
    grader-visible output (falling back to request order)."""
    for r in proxy:
        if r.get("content") and out_text and r["content"] == out_text:
            return r
    for r in proxy:
        c = r.get("content") or ""
        if c and out_text and out_text.startswith(c[:200]) and len(c) > 100:
            return r
    if idx < len(proxy):
        return proxy[idx]
    return None


rows = []
tags = args.tags.split() if args.tags else sorted(
    os.path.basename(p) for p in glob.glob(os.path.join(args.keepdir, "*")) if os.path.isdir(p))

for tag in tags:
    data, d = load_tag(tag)
    if data is None:
        print(f"MISSING {tag}", file=sys.stderr)
        continue
    m = re.match(r"T(\d+)-n(\d+)", tag)
    T, N = (m.group(1), m.group(2)) if m else ("?", "?")
    scen = data["scen"]
    ev = data["eval"]
    for i, prob in enumerate(scen):
        out = (prob.get("output_list") or [""])[0] or ""
        code = (prob.get("code_list") or [""])[0] or ""
        graded = bool((ev[i].get("graded_list") or [False])[0]) if i < len(ev) else False
        meta = (ev[i].get("metadata") or [""])[0] if i < len(ev) else ""
        try:
            mj = json.loads(meta) if isinstance(meta, str) and meta.strip().startswith("{") else {}
        except Exception:
            mj = {}
        rec = match_proxy(out, data["proxy"], i)
        tot = rec.get("completion_tokens") if rec else None
        rt = rec.get("reasoning_tokens") if rec else None
        ct = rec.get("content_tokens") if rec else None
        fr = rec.get("finish_reason") if rec else None
        fs, closed = fence_state(out)
        stop = {"length": f"budget({N})", "stop": "EOS"}.get(fr, fr or "?")
        rows.append(dict(
            tag=tag, T=int(T), budget=int(N), idx=i,
            qid=prob.get("question_id"), title=prob.get("question_title"),
            difficulty=prob.get("difficulty"),
            result="PASS" if graded else "FAIL",
            total_tokens=tot, reasoning_tokens=rt, content_tokens=ct,
            stop=stop, fence=fs, closed=closed,
            code_len=len(code), out_len=len(out),
            err=(mj.get("error_message") or "")[:120].replace("\n", " "),
        ))

if rows:
    with open(args.csv, "w", newline="") as fh:
        w = __import__("csv").DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

# ---- matrix tables, one per budget ----
for budget in sorted({r["budget"] for r in rows}, reverse=True):
    print(f"\n### max_tokens = {budget}")
    print(f"{'T':>2} | " + " | ".join(f"p{i}" for i in range(5)) + " | pass | tot_tok | reas_tok")
    for T in sorted({r["T"] for r in rows}):
        rr = [r for r in rows if r["T"] == T and r["budget"] == budget]
        if not rr:
            continue
        cells = []
        for r in rr:
            tagc = "P" if r["result"] == "PASS" else "F"
            cells.append(f"{tagc} {r['total_tokens']}/{r['stop'][:8]}/{'F+' if r['closed'] else 'F-'}")
        print(f"{T:>2} | " + " | ".join(cells)
              + f" | {sum(r['result']=='PASS' for r in rr)}/5"
              + f" | {sum((r['total_tokens'] or 0) for r in rr)}"
              + f" | {sum((r['reasoning_tokens'] or 0) for r in rr)}")

print("\n### per-problem detail")
for r in rows:
    print(f"{r['tag']:<10} {r['qid']:<8} {r['difficulty']:<6} {r['result']:<4} "
          f"tot={str(r['total_tokens']):>5} reas={str(r['reasoning_tokens']):>5} "
          f"cont={str(r['content_tokens']):>5} {r['stop']:<11} fence={r['fence']:<12} "
          f"code={r['code_len']:>5} {r['err'][:60]}")
print(f"\nCSV -> {args.csv}")
