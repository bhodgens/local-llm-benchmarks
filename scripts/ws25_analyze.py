#!/usr/bin/env python3
"""WS25 analysis: 20-problem x T=1/2/3 matrix (transplanted head, MTP on, 4096 cap).
Emits ws25-matrix.csv + the token-efficiency analysis (matched outcomes,
per-passing-solution, intent-to-treat, per-problem ratios, quality-gain list)."""
import json, os, re, csv, statistics as st

RES = "/home/caimlas/llm-benchmarks/results"
KEEP = f"{RES}/ws25-out"
TAGS = ["T1-n4096", "T2-n4096", "T3-n4096"]
TS = {"T1-n4096": 1, "T2-n4096": 2, "T3-n4096": 3}

def fence(text):
    n = text.count("```")
    return ("closed" if n and n % 2 == 0 else ("unterminated" if n % 2 else "no-fence")), (n > 0 and n % 2 == 0)

def load_tag(tag):
    d = os.path.join(KEEP, tag)
    ev_p = os.path.join(d, "Scenario.codegeneration_1_0.0_eval_all.json")
    sc_p = os.path.join(d, "Scenario.codegeneration_1_0.0.json")
    if not (os.path.exists(ev_p) and os.path.exists(sc_p)):
        return None
    ev = json.load(open(ev_p)); sc = json.load(open(sc_p))
    proxy = []
    pj = f"{RES}/ws25-{tag}-proxy.jsonl"
    if os.path.exists(pj):
        for line in open(pj):
            line = line.strip()
            if line:
                proxy.append(json.loads(line))
    rows = []
    for i, prob in enumerate(sc):
        out = (prob.get("output_list") or [""])[0] or ""
        code = (prob.get("code_list") or [""])[0] or ""
        graded = bool((ev[i].get("graded_list") or [False])[0]) if i < len(ev) else False
        rec = None
        for r in proxy:
            if r.get("content") == out and out:
                rec = r; break
        if rec is None:
            for r in proxy:
                c = r.get("content") or ""
                if c and out and out.startswith(c[:200]) and len(c) > 100:
                    rec = r; break
        if rec is None and i < len(proxy):
            rec = proxy[i]
        fs, closed = fence(out)
        rows.append({
            "T": TS[tag], "qid": prob.get("question_id"),
            "title": prob.get("question_title", ""),
            "pass": int(bool(graded)),
            "total_tokens": (rec or {}).get("completion_tokens"),
            "reasoning_tokens": (rec or {}).get("reasoning_tokens"),
            "content_tokens": (rec or {}).get("content_tokens"),
            "finish": (rec or {}).get("finish_reason"),
            "fence": fs, "closed": int(closed),
            "code_len": len(code),
        })
    return rows

data = {}
for tag in TAGS:
    r = load_tag(tag)
    if r:
        data[TS[tag]] = r

if not data:
    print("NO DATA YET"); raise SystemExit

with open(f"{RES}/ws25-matrix.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(next(iter(data.values()))[0].keys()))
    w.writeheader()
    for T in sorted(data):
        w.writerows(data[T])

qids = [r["qid"] for r in data[sorted(data)[0]]]
print("per-cell pass:", {T: sum(r["pass"] for r in data[T]) for T in data},
      "n:", {T: len(data[T]) for T in data})
print("closing fence:", {T: sum(r["closed"] for r in data[T]) for T in data})
print("finish=stop:", {T: sum(1 for r in data[T] if r["finish"] == "stop") for T in data})
print()
hdr = f"{'qid':>8} " + "".join(f"| T{T}: pass rt tt fence stop " for T in sorted(data))
print(hdr)
for q in qids:
    line = f"{q:>8} "
    for T in sorted(data):
        r = next((x for x in data[T] if x["qid"] == q), None)
        if r:
            line += f"| {r['pass']}  {r['reasoning_tokens']} {r['total_tokens']} {r['fence'][:6]} {r['finish']} "
    print(line)

# ---- pre-screen (T=1 termination) ----
if 1 in data:
    t1 = {r["qid"]: r for r in data[1]}
    screen = [q for q in qids if t1[q]["closed"] or t1[q]["finish"] == "stop"]
    print("\nPRE-SCREEN T=1 terminating subset (%d/20): %s" % (len(screen), ",".join(screen)))
    print("non-terminating:", [q for q in qids if q not in screen])

# ---- 4a matched outcome ----
print("\n4a MATCHED-OUTCOME reasoning-token deltas (pass at both depths):")
for a, b in [(1, 2), (1, 3), (2, 3)]:
    if a in data and b in data:
        deltas = []
        for q in qids:
            ra = next((x for x in data[a] if x["qid"] == q), None)
            rb = next((x for x in data[b] if x["qid"] == q), None)
            if ra and rb and ra["pass"] and rb["pass"] and ra["reasoning_tokens"] and rb["reasoning_tokens"]:
                d = rb["reasoning_tokens"] - ra["reasoning_tokens"]
                deltas.append((q, ra["reasoning_tokens"], rb["reasoning_tokens"], d))
        if deltas:
            ds = [x[3] for x in deltas]
            print(f"  T{a}->T{b}: n={len(deltas)} median={st.median(ds):.0f} mean={st.mean(ds):.0f} "
                  f"totalA={sum(x[1] for x in deltas)} totalB={sum(x[2] for x in deltas)} "
                  f"pct={100*(sum(x[2] for x in deltas)-sum(x[1] for x in deltas))/sum(x[1] for x in deltas):.1f}%")
            for x in deltas:
                print(f"     {x[0]}: {x[1]} -> {x[2]} ({x[3]:+d})")

# ---- 4b per-passing-solution ----
print("\n4b PER-PASSING-SOLUTION total reasoning tokens / passes:")
for T in sorted(data):
    passes = [r for r in data[T] if r["pass"]]
    tot = sum(r["reasoning_tokens"] or 0 for r in passes)
    print(f"  T={T}: passes={len(passes)} reasoning_on_passes={tot} per_pass={tot/len(passes):.0f}" if passes else f"  T={T}: passes=0")

# ---- 4c intent-to-treat ----
print("\n4c INTENT-TO-TREAT totals (all reasoning tokens):")
for T in sorted(data):
    tot = sum(r["reasoning_tokens"] or 0 for r in data[T])
    tsub = sum(r["reasoning_tokens"] or 0 for r in data[T] if r["closed"] or r["finish"] == "stop")
    nsub = sum(1 for r in data[T] if r["closed"] or r["finish"] == "stop")
    print(f"  T={T}: all20={tot} (median/problem={st.median([r['reasoning_tokens'] or 0 for r in data[T]]):.0f})  "
          f"terminating={tsub} over n={nsub} (median={st.median([r['reasoning_tokens'] or 0 for r in data[T] if r['closed'] or r['finish']=='stop'] or [0]):.0f})")

# ---- 4d ratios ----
print("\n4d PER-PROBLEM RATIOS T2/T1 and T3/T1 (reasoning tokens):")
for b in (2, 3):
    if b in data and 1 in data:
        rs = []
        for q in qids:
            ra = next((x for x in data[1] if x["qid"] == q), None)
            rb = next((x for x in data[b] if x["qid"] == q), None)
            if ra and rb and ra["reasoning_tokens"]:
                rs.append((q, rb["reasoning_tokens"] / ra["reasoning_tokens"]))
        if rs:
            v = sorted(x[1] for x in rs)
            q1 = st.quantiles(v, n=4)[0]; q3 = st.quantiles(v, n=4)[-1]
            print(f"  T{b}/T1: n={len(v)} median={st.median(v):.3f} IQR=[{q1:.3f},{q3:.3f}] mean={st.mean(v):.3f}")

# ---- 4e quality gain ----
print("\n4e QUALITY-GAIN (deeper passes, T=1 fails):")
if 1 in data:
    for b in (2, 3):
        if b in data:
            for q in qids:
                ra = next((x for x in data[1] if x["qid"] == q), None)
                rb = next((x for x in data[b] if x["qid"] == q), None)
                if ra and rb and rb["pass"] and not ra["pass"]:
                    print(f"  {q}: T=1 FAIL -> T={b} PASS")
print("\n4e QUALITY-LOSS (T=1 passes, deeper fails):")
if 1 in data:
    for b in (2, 3):
        if b in data:
            for q in qids:
                ra = next((x for x in data[1] if x["qid"] == q), None)
                rb = next((x for x in data[b] if x["qid"] == q), None)
                if ra and rb and ra["pass"] and not rb["pass"]:
                    print(f"  {q}: T=1 PASS -> T={b} FAIL")
