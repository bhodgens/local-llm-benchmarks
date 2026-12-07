#!/usr/bin/env python3
"""WS7 analysis: LoopCD omega sweep at T=2 and T=3, 4096-token cap.

Per problem: LCB grade, completion tokens, reasoning tokens (exact, from the
passive proxy's /tokenize of reasoning_content), content tokens, finish_reason,
closing-fence state, extracted code length.
Per cell: passes, reasoning total, reasoning-per-pass, closing-fence count,
plus the graph's logged omega and the t/s depth fingerprint (sanity guard).

Usage: ws8-analyze.py [--keepdir DIR] [--csv PATH] [--tags "a b c"]
"""
import argparse
import csv as csvmod
import glob
import json
import os
import re
import sys

RES = "/home/caimlas/llm-benchmarks/results"

ap = argparse.ArgumentParser()
ap.add_argument("--keepdir", default=f"{RES}/ws8-out")
ap.add_argument("--csv", default=f"{RES}/ws8-results.csv")
ap.add_argument("--tags", default="")
args = ap.parse_args()


def load_tag(tag):
    d = os.path.join(args.keepdir, tag)
    if not os.path.isdir(d):
        return None
    ev = glob.glob(os.path.join(d, "*_eval_all.json"))
    sc = [p for p in glob.glob(os.path.join(d, "Scenario*.json")) if "_eval" not in p]
    if not ev or not sc:
        return None
    proxy = []
    pj = os.path.join(RES, f"ws8-{tag}-proxy.jsonl")
    if os.path.exists(pj):
        for line in open(pj):
            line = line.strip()
            if line:
                proxy.append(json.loads(line))
    return {
        "eval": json.load(open(ev[0])),
        "scen": json.load(open(sorted(sc)[0])),
        "proxy": proxy,
        "srv": os.path.join(RES, f"ws8-{tag}-server.log"),
    }


def server_facts(path):
    """Sanity guard: what omega did the graph actually build with, and at what depth."""
    out: dict = {"omega_logged": None, "passes_logged": None, "override": None, "tps": None,
                 "omega_default": None}
    if not os.path.exists(path):
        return out
    txt = open(path, errors="replace").read()
    m = re.findall(r"build_loopcd_hidden:.*?omega=([0-9.]+) passes=(\d+)", txt)
    if m:
        vals = sorted({float(a) for a, _ in m})
        out["omega_logged"] = ",".join(f"{v:.3f}" for v in vals)
    # graph line fires on every build, including the omega==0 short-circuit
    gp = re.findall(r"looped graph passes = (\d+)", txt)
    if gp:
        out["passes_logged"] = gp[-1]
    # the log callback splits the value across writes, so the line reads
    # "... 'think_omega_t2' = 0.00.612.874 I 0.050000"; take the LAST float on the line
    for line in txt.splitlines():
        if "Using metadata override (float) 'qwen35_looped.loop.think_omega_t" in line:
            fl = re.findall(r"\d+\.\d+", line)
            if fl:
                out["override"] = fl[-1]
    dm = re.findall(r"qwen35_looped\.loop\.think_omega_t(\d)\s+f32\s+=\s*([0-9.]+)", txt)
    if dm:
        seen = {}
        for k, v in dm:
            seen.setdefault(k, v)
        out["omega_default"] = " ".join(f"t{k}={v}" for k, v in sorted(seen.items()))
    tp = re.findall(r"tg =\s*([0-9.]+) t/s", txt)
    if tp:
        # median-ish: last reported rate
        out["tps"] = tp[-1]
    return out


def fence_state(text):
    n = text.count("```")
    if n == 0:
        return "no-fence", False
    return ("closed" if n % 2 == 0 else "unterminated"), n % 2 == 0


def match_proxy(out_text, proxy, idx):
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


rows, cells = [], []
tags = args.tags.split() if args.tags else sorted(
    os.path.basename(p) for p in glob.glob(os.path.join(args.keepdir, "*")) if os.path.isdir(p))

for tag in tags:
    data = load_tag(tag)
    if data is None:
        print(f"MISSING {tag}", file=sys.stderr)
        continue
    m = re.match(r"T(\d+)-o(\d+)-n(\d+)", tag)
    if not m:
        print(f"UNPARSED TAG {tag}", file=sys.stderr)
        continue
    T, OM, N = int(m.group(1)), int(m.group(2)) / 100.0, int(m.group(3))
    facts = server_facts(data["srv"])
    scen, ev = data["scen"], data["eval"]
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
        fs, closed = fence_state(out)
        fr = rec.get("finish_reason") if rec else None
        rows.append(dict(
            tag=tag, T=T, omega=OM, budget=N, idx=i,
            qid=prob.get("question_id"), title=prob.get("question_title"),
            difficulty=prob.get("difficulty"),
            result="PASS" if graded else "FAIL",
            total_tokens=rec.get("completion_tokens") if rec else None,
            reasoning_tokens=rec.get("reasoning_tokens") if rec else None,
            content_tokens=rec.get("content_tokens") if rec else None,
            stop={"length": f"budget({N})", "stop": "EOS"}.get(fr, fr or "?"),
            fence=fs, closed=closed, code_len=len(code),
            err=(mj.get("error_message") or "")[:120].replace("\n", " "),
            omega_logged=facts["omega_logged"], passes_logged=facts["passes_logged"],
            override_logged=facts["override"], omega_model_default=facts["omega_default"],
            tps=facts["tps"],
        ))
    rr = [r for r in rows if r["tag"] == tag]
    passes = sum(r["result"] == "PASS" for r in rr)
    reas = sum((r["reasoning_tokens"] or 0) for r in rr)
    tot = sum((r["total_tokens"] or 0) for r in rr)
    cells.append(dict(
        tag=tag, T=T, omega=OM, budget=N, passes=passes, nprob=len(rr),
        closed=sum(1 for r in rr if r["closed"]),
        reasoning_total=reas, total_total=tot,
        reasoning_per_pass=(round(reas / passes, 1) if passes else None),
        tokens_per_pass=(round(tot / passes, 1) if passes else None),
        passed=" ".join(r["qid"] for r in rr if r["result"] == "PASS"),
        omega_logged=facts["omega_logged"], passes_logged=facts["passes_logged"],
        override_logged=facts["override"], tps=facts["tps"],
    ))

if rows:
    with open(args.csv, "w", newline="") as fh:
        w = csvmod.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

# ---- per-depth cell tables ----
for T in sorted({c["T"] for c in cells}):
    cc = sorted([c for c in cells if c["T"] == T], key=lambda c: c["omega"])
    print(f"\n### T={T}  (max_tokens={cc[0]['budget']})")
    print(f"{'omega':>5} | {'pass':>4} | {'reas_tok':>8} | {'tok/pass':>8} | {'reas/pass':>9} | fence | what passed")
    for c in cc:
        print(f"{c['omega']:>5.2f} | {c['passes']:>2}/{c['nprob']}  | {c['reasoning_total']:>8} | "
              f"{str(c['tokens_per_pass']):>8} | {str(c['reasoning_per_pass']):>9} | "
              f"{c['closed']:>2}/5  | {c['passed']}")

print("\n### sanity guard (logged omega per cell)")
print(f"{'tag':<18} {'model_default':>22} {'override':>9} {'omega_in_graph':>15} {'passes':>6} {'t/s':>6}")
model_default = {r["tag"]: r["omega_model_default"] for r in rows}
for c in sorted(cells, key=lambda c: (c["T"], c["omega"])):
    print(f"{c['tag']:<18} {str(model_default.get(c['tag'])):>22} {str(c['override_logged']):>9} "
          f"{str(c['omega_logged']):>15} {str(c['passes_logged']):>6} {str(c['tps']):>6}")

print("\n### per-problem detail")
for r in rows:
    print(f"{r['tag']:<18} {r['qid']:<8} {r['result']:<4} tot={str(r['total_tokens']):>5} "
          f"reas={str(r['reasoning_tokens']):>5} cont={str(r['content_tokens']):>5} "
          f"{r['stop']:<11} fence={r['fence']:<12} code={r['code_len']:>5} {r['err'][:50]}")
print(f"\nCSV -> {args.csv}")
