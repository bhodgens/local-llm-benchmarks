#!/usr/bin/env python3
"""WS26 analysis: compare ws26 raw-loop (zeroed mixer) and sampled runs against the
ws25 baseline. Emits per-problem stop reason + fence-closure + pass, and classifies
failure signatures from the proxy-recorded reasoning/content text."""
import json, os, re, csv

RES = "/home/caimlas/llm-benchmarks/results"
KEEP = f"{RES}/ws26-out"
KEEP25 = f"{RES}/ws25-out"

RUNS = {
    ("ws25", 2): (KEEP25, "T2-n4096", f"{RES}/ws25-T2-n4096-proxy.jsonl"),
    ("ws25", 3): (KEEP25, "T3-n4096", f"{RES}/ws25-T3-n4096-proxy.jsonl"),
    ("ws26raw", 2): (KEEP, "raw-T2-n4096", f"{RES}/ws26-raw-T2-n4096-proxy.jsonl"),
    ("ws26raw", 3): (KEEP, "raw-T3-n4096", f"{RES}/ws26-raw-T3-n4096-proxy.jsonl"),
    ("ws26samp", 2): (KEEP, "samp-T2-n4096", f"{RES}/ws26-samp-T2-n4096-proxy.jsonl"),
}

def fence(text):
    n = text.count("```")
    return ("closed" if n and n % 2 == 0 else ("unterminated" if n % 2 else "no-fence")), (n > 0 and n % 2 == 0)

REPEAT_TOKENS = re.compile(r"(?:\d[\d,.:;|(){}\[\]<>=+\-*/]{6,}|[\d.]{12,}|(?:\d+\s){8,}|\(\s*\)\s*(?:\(\s*\)\s*){3,}|[{}()\[\]]{10,})")

def degenerate_score(text):
    """Heuristic: fraction of long digit/symbol garbage runs vs normal prose."""
    if not text:
        return 0.0
    # lines that are mostly digits/symbols with few letters
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return 0.0
    bad = 0
    for l in lines:
        letters = sum(ch.isalpha() for ch in l)
        digits = sum(ch.isdigit() for ch in l)
        if len(l) > 20 and digits > 3 * max(letters, 1):
            bad += 1
    # plus long unbroken digit runs
    runs = REPEAT_TOKENS.findall(text)
    garbys = sum(1 for r in runs if len(re.sub(r"\D", "", r)) >= 12)
    return min(1.0, (bad / max(len(lines), 1)) + 0.2 * min(garbys, 3))

def load(tag_dir, tag, proxy_path):
    ev_p = os.path.join(tag_dir, tag, "Scenario.codegeneration_1_0.0_eval_all.json")
    sc_p = os.path.join(tag_dir, tag, "Scenario.codegeneration_1_0.0.json")
    if not (os.path.exists(ev_p) and os.path.exists(sc_p)):
        return None
    ev = json.load(open(ev_p)); sc = json.load(open(sc_p))
    proxy = []
    if os.path.exists(proxy_path):
        for line in open(proxy_path):
            line = line.strip()
            if line:
                proxy.append(json.loads(line))
    rows = []
    for i, prob in enumerate(sc):
        out = (prob.get("output_list") or [""])[0] or ""
        graded = bool((ev[i].get("graded_list") or [False])[0]) if i < len(ev) else False
        rec = None
        for r in proxy:
            if r.get("content") == out and out:
                rec = r; break
        if rec is None and i < len(proxy):
            rec = proxy[i]
        fs, closed = fence(out)
        full = ((rec or {}).get("reasoning_text") or "") + "\n" + out
        dscore = degenerate_score(full)
        rows.append({
            "qid": prob.get("question_id"),
            "pass": int(bool(graded)),
            "finish": (rec or {}).get("finish_reason"),
            "closed": int(closed), "fence": fs,
            "completion_tokens": (rec or {}).get("completion_tokens"),
            "degen": round(dscore, 2),
        })
    return rows

results = {}
for (name, T), (d, tag, pj) in RUNS.items():
    rows = load(d, tag, pj)
    if rows:
        results[(name, T)] = rows

with open(f"{RES}/ws26-matrix.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["run", "T", "qid", "pass", "finish", "closed", "completion_tokens", "degen_score"])
    for (name, T), rows in sorted(results.items()):
        for r in rows:
            w.writerow([name, T, r["qid"], r["pass"], r["finish"], r["closed"], r["completion_tokens"], r["degen"]])

print("== summary ==")
for (name, T), rows in sorted(results.items()):
    n = len(rows)
    p = sum(r["pass"] for r in rows)
    c = sum(r["closed"] for r in rows)
    stop = sum(1 for r in rows if r["finish"] == "stop")
    length = sum(1 for r in rows if r["finish"] == "length")
    print(f"{name} T={T}: pass {p}/{n}  closed-fence {c}/{n}  finish=stop {stop}  finish=length {length}")
    fails = [r for r in rows if not r["pass"]]
    crash = sum(1 for r in fails if r["degen"] >= 0.5)
    ramble = len(fails) - crash
    print(f"   failures: {len(fails)}  degenerate-garbage: {crash}  coherent-ramble: {ramble}")
    for r in fails:
        print(f"   - {r['qid']}: finish={r['finish']} closed={r['closed']} tok={r['completion_tokens']} degen={r['degen']}")

# paired comparison ws25 vs ws26raw
print("\n== per-problem pairing (pass / closed) ==")
for T in (2, 3):
    a = results.get(("ws25", T)); b = results.get(("ws26raw", T))
    if not (a and b):
        continue
    for ra, rb in zip(a, b):
        ch = "" if (ra["pass"] == rb["pass"] and ra["closed"] == rb["closed"]) else "  <-- CHANGED"
        print(f"T={T} {ra['qid']}: ws25 pass={ra['pass']} closed={ra['closed']} len={ra['completion_tokens']} | raw pass={rb['pass']} closed={rb['closed']} len={rb['completion_tokens']}{ch}")
