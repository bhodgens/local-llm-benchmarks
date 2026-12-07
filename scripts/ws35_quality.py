#!/usr/bin/env python3
"""ws35_quality.py — quality/wall pass-matrix across depth tags (WS35 toolset).

USAGE:
    ws35_quality.py result1.json [result2.json ...]          # documented schema
    ws35_quality.py --from-ws25 RES_DIR TAG1 TAG2 ...         # adapt ws25-out dirs

DOCUMENTED INPUT SCHEMA (one JSON per tag, or a list of such dicts):
    {"tag": "T2-n4096", "problems": [
        {"question_id": "1873_A", "finish_reason": "stop"|"length",
         "completion_tokens": 938, "extracted_code_chars": 1234,
         "passed": true|false}, ...]}

WHAT IT EMITS:
  * pass matrix (rows=question_id, cols=tags) + per-tag pass rate;
  * WALL detection: finish_reason=="length" AND extracted_code_chars==0
    (hit token cap with no extractable code — model looping, produced nothing);
  * termination rate per tag: share of problems finishing with "stop";
  * for every tag PAIR: paired contest counts (wins/losses/ties on `passed`,
    wins/losses on completion_tokens as a length proxy) and an exact two-sided
    sign-test p-value (binomial, stdlib only — no scipy).

--from-ws25 builds the schema from existing ws25-style runs:
  RES_DIR/ws25-out/TAG/Scenario.codegeneration_1_0.0_eval_all.json (pass+code)
  + RES_DIR/ws25-<TAG>-proxy.jsonl (finish_reason/completion_tokens, joined by
  matching extracted output text; falls back to seq order). Self-tested
  2026-12-02 on ws25 T1/T2/T3 (T3 shows the wall signature).
Exit code 0. --json dumps the machine-readable matrix.
"""
import argparse
import itertools
import json
import math
import os
import re
import sys
from collections import defaultdict


def sign_test_p(wins, losses):
    """Exact two-sided sign test under H0 p=0.5 (ignores ties)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def load_docs(paths):
    docs = []
    for p in paths:
        d = json.load(open(p))
        if isinstance(d, list):
            docs.extend(d)
        else:
            docs.append(d)
    return [d for d in docs if isinstance(d, dict) and "tag" in d]


FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)


def extract_code(text):
    """Total chars inside python fences (what lcb extracts)."""
    if not text:
        return 0
    return sum(len(m) for m in FENCE_RE.findall(text))


def from_ws25(res_dir, tag, layout="auto"):
    if layout == "auto":
        layout = "ws25" if os.path.isdir(os.path.join(res_dir, "ws25-out")) else "lcb"
    if layout == "lcb":  # ws35_run.sh cell layout: $OUTDIR/lcb/$TAG + $OUTDIR/$TAG-proxy.jsonl
        scen = os.path.join(res_dir, "lcb", tag,
                            "Scenario.codegeneration_1_0.0_eval_all.json")
        pj = os.path.join(res_dir, f"{tag}-proxy.jsonl")
    else:
        scen = os.path.join(res_dir, "ws25-out", tag,
                            "Scenario.codegeneration_1_0.0_eval_all.json")
        pj = os.path.join(res_dir, f"ws25-{tag}-proxy.jsonl")
    if not os.path.exists(scen):
        scen = os.path.join(os.path.dirname(os.path.dirname(scen)),
                            "Scenario.codegeneration_1_0.0.json")
    if not os.path.exists(scen):
        raise FileNotFoundError(scen)
    probs = json.load(open(scen))
    proxy = []
    if os.path.exists(pj):
        for line in open(pj):
            line = line.strip()
            if line:
                proxy.append(json.loads(line))
    used = set()

    def match(out_text):
        for i, r in enumerate(proxy):
            if i in used:
                continue
            if out_text and r.get("content") and r["content"] == out_text:
                used.add(i)
                return r
        return None

    rows = []
    for i, p in enumerate(probs):
        out = (p.get("output_list") or [""])[0] or ""
        rec = match(out)
        if rec is None and i < len(proxy) and i not in used:
            rec = proxy[i]
            used.add(i)
        code_chars = extract_code(out)
        if not code_chars and p.get("code_list"):
            code_chars = len((p["code_list"] or [""])[0] or "")
        graded = p.get("graded_list") or [False]
        rows.append({
            "question_id": p.get("question_id", f"idx{i}"),
            "finish_reason": (rec or {}).get("finish_reason", "unknown"),
            "completion_tokens": (rec or {}).get("completion_tokens"),
            "extracted_code_chars": code_chars,
            "passed": bool(graded[0]) if graded else False,
        })
    return {"tag": tag, "problems": rows}


def analyze(docs):
    tags = [d["tag"] for d in docs]
    by_tag = {d["tag"]: {p["question_id"]: p for p in d["problems"]} for d in docs}
    qids = list(dict.fromkeys(q for d in docs for q in by_tag[d["tag"]]))

    print("== pass matrix ==")
    header = f"{'problem':14s}" + "".join(f"{t:>14s}" for t in tags)
    print(header)
    passes = defaultdict(int)
    for q in qids:
        line = f"{q:14s}"
        for t in tags:
            p = by_tag[t].get(q)
            if p is None:
                line += f"{'--':>14s}"
            else:
                mark = "PASS" if p.get("passed") else "fail"
                if p.get("finish_reason") == "length" and not p.get("extracted_code_chars"):
                    mark += "+WALL"
                line += f"{mark:>14s}"
                if p.get("passed"):
                    passes[t] += 1
        print(line)

    print("\n== per-tag ==")
    for t in tags:
        n = len(by_tag[t])
        walls = [q for q, p in by_tag[t].items()
                 if p.get("finish_reason") == "length" and not p.get("extracted_code_chars")]
        stops = sum(1 for p in by_tag[t].values() if p.get("finish_reason") == "stop")
        lens = [p["completion_tokens"] for p in by_tag[t].values()
                if p.get("completion_tokens")]
        med = sorted(lens)[len(lens) // 2] if lens else 0
        term = (n - len(walls)) / n if n else 0
        print(f"  {t:14s} pass {passes[t]:2d}/{n:2d} ({100*passes[t]/max(1,n):.0f}%)  "
              f"stop-rate {stops}/{n} ({100*stops/max(1,n):.0f}%)  "
              f"walls {len(walls)} ({', '.join(walls) if walls else 'none'})  "
              f"median tok {med}  usable-term {100*term:.0f}%")

    print("\n== paired contests (sign test) ==")
    pair_out = []
    for a, b in itertools.combinations(tags, 2):
        w = l = tie = 0
        lw = ll = 0
        for q in qids:
            pa, pb = by_tag[a].get(q), by_tag[b].get(q)
            if not pa or not pb:
                continue
            if pa.get("passed") and not pb.get("passed"):
                w += 1
            elif pb.get("passed") and not pa.get("passed"):
                l += 1
            else:
                tie += 1
            ta, tb = pa.get("completion_tokens"), pb.get("completion_tokens")
            if ta and tb:
                if tb > ta:
                    ll += 1
                elif ta > tb:
                    lw += 1
        p_pass = sign_test_p(w, l)
        p_len = sign_test_p(lw, ll)
        verdict = "SIG" if p_pass < 0.05 else "ns"
        print(f"  {a} vs {b}: quality +{w}/-{l}/{tie} ties p={p_pass:.4f} [{verdict}] | "
              f"{b} longer {ll}/-{lw} p={p_len:.4f}")
        pair_out.append({"a": a, "b": b, "pass_wins": w, "pass_losses": l,
                         "ties": tie, "p_pass": p_pass,
                         "len_b_longer": ll, "len_a_longer": lw, "p_len": p_len})
    return {"tags": tags, "matrix": {q: {t: by_tag[t].get(q) for t in tags} for q in qids},
            "pairs": pair_out}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ws35_quality.py")
    ap.add_argument("files", nargs="*", help="result JSONs in documented schema")
    ap.add_argument("--from-ws25", nargs="+", metavar="ARG",
                    help="RES_DIR TAG [TAG ...]: adapt existing ws25-out dirs instead")
    ap.add_argument("--json", dest="json_out")
    args = ap.parse_args(argv)

    if args.from_ws25:
        res_dir, tags = args.from_ws25[0], args.from_ws25[1:]
        docs = [from_ws25(res_dir, t) for t in tags]
    elif args.files:
        docs = load_docs(args.files)
    else:
        ap.print_help()
        return 2
    if not docs:
        print("no input docs")
        return 2
    out = analyze(docs)
    if args.json_out:
        json.dump(out, open(args.json_out, "w"), indent=2)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
