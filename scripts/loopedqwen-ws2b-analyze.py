#!/usr/bin/env python3
"""WS2b analysis: per-run per-problem pass/fail, gen tokens, stop reason, fence validity."""
import json, re, os, sys, csv

KEEP = "/home/caimlas/llm-benchmarks/results/ws2b-out"
RES  = "/home/caimlas/llm-benchmarks/results"
TAGS = ["T2_om000", "T2_om015", "T2_om025", "T3_om000", "T3_om015", "T1_control"]
LABEL = {"T2_om000": ("2", "0.00"), "T2_om015": ("2", "0.15"), "T2_om025": ("2", "0.25(default)"),
         "T3_om000": ("3", "0.00"), "T3_om015": ("3", "0.15(default)"), "T1_control": ("1", "n/a (stock parity)")}

def server_requests(tag):
    """ordered per-request (gen_tokens, truncated) from the server log"""
    p = f"{RES}/ws2b-{tag}-server.log"
    reqs = []
    cur = None
    for line in open(p, errors="replace"):
        # NOTE: "prompt eval time" also contains "eval time"; require the bare field.
        m = re.search(r"\|\s+eval time =\s*[\d.]+ ms /\s*(\d+) tokens", line)
        if m:
            cur = {"tokens": int(m.group(1)), "truncated": None}
            reqs.append(cur)
        m2 = re.search(r"release:.*?n_tokens = (\d+), truncated = (\d+)", line)
        if m2 and cur is not None and cur["truncated"] is None:
            cur["truncated"] = int(m2.group(2))
    return reqs

def fence_state(text):
    """(state, closed) for a ``` fence in the raw model output"""
    n = text.count("```")
    if n == 0:
        return "no-fence", False
    closed = (n % 2 == 0)
    return ("closed" if closed else "unterminated"), closed

rows = []
for tag in TAGS:
    d = f"{KEEP}/{tag}"
    if not os.path.isdir(d):
        print(f"MISSING {tag}", file=sys.stderr); continue
    f = [x for x in os.listdir(d) if x.endswith("_eval_all.json")]
    if not f:
        print(f"NO eval_all in {tag}: {os.listdir(d)}", file=sys.stderr); continue
    data = json.load(open(os.path.join(d, f[0])))
    reqs = server_requests(tag)
    T, om = LABEL[tag]
    if len(reqs) != len(data):
        print(f"WARN {tag}: {len(reqs)} server requests vs {len(data)} problems", file=sys.stderr)
    for i, prob in enumerate(data):
        out = (prob.get("output_list") or [""])[0] or ""
        code = (prob.get("code_list") or [""])[0] or ""
        graded = bool((prob.get("graded_list") or [False])[0])
        meta = (prob.get("metadata") or [""])[0] or ""
        try:
            mj = json.loads(meta) if meta.strip().startswith("{") else {}
        except Exception:
            mj = {}
        err = mj.get("error_message", "")
        tok = reqs[i]["tokens"] if i < len(reqs) else None
        trunc = reqs[i]["truncated"] if i < len(reqs) else None
        fs, closed = fence_state(out)
        if trunc == 1 or (tok is not None and tok >= 2048):
            stop = "budget(2048)"
        elif tok is not None:
            stop = "EOS"
        else:
            stop = "?"
        rows.append(dict(tag=tag, T=T, omega=om, idx=i,
                         qid=prob.get("question_id"), title=prob.get("question_title"),
                         difficulty=prob.get("difficulty"),
                         result="PASS" if graded else "FAIL",
                         tokens=tok, stop=stop, fence=fs, closed=closed,
                         code_len=len(code), out_len=len(out),
                         err=err[:110].replace("\n", " ")))

with open(f"{RES}/ws2b-results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

# console tables
hdr = f"{'T':>2} {'omega':>14} | " + " | ".join(f"p{i}" for i in range(5))
print(hdr)
for tag in TAGS:
    rr = [r for r in rows if r["tag"] == tag]
    if not rr: continue
    cells = []
    for r in rr:
        cells.append(f"{r['result'][0]} {r['tokens']}/{r['stop'][:4]}/{'F+' if r['closed'] else 'F-'}")
    print(f"{LABEL[tag][0]:>2} {LABEL[tag][1]:>14} | " + " | ".join(cells)
          + f"  => {sum(r['result']=='PASS' for r in rr)}/5, tot_tok={sum(r['tokens'] or 0 for r in rr)}")
print()
for r in rows:
    print(f"{r['tag']:<10} {r['qid']:<8} {r['result']:<4} tok={str(r['tokens']):>5} {r['stop']:<12} "
          f"fence={r['fence']:<12} code_len={r['code_len']:>5} {r['err'][:70]}")
