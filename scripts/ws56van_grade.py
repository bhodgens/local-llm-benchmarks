#!/usr/bin/env python3
"""WS47 offline grader: grade ws47-<tag>-candidates.json with LCB codegen_metrics.
Run on socrates with ~/bench-venv/bin/python.  usage: ws47_grade.py <tag>
Writes ~/llm-benchmarks/results/ws47-<tag>-graded.json.
"""
import json, os, sys
sys.path.insert(0, os.path.expanduser("~/git/LiveCodeBench"))
from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
from lcb_runner.evaluation import codegen_metrics

tag = sys.argv[1]
RES = os.path.expanduser("~/llm-benchmarks/results/ws56van")
cands = json.load(open("%s/van-%s-candidates.json" % (RES, tag)))
qids = json.load(open(os.path.expanduser("~/ws25-qids.json")))
bm = load_code_generation_dataset("release_latest")
by = {p.question_id: p for p in bm}
qs = [q for q in qids if q in by]
assert len(qs) == 20, "resolved %d of 20" % len(qs)
missing = [q for q in qids if q not in cands]
if missing:
    print("WARNING MISSING CANDIDATES:", missing)
samples = [by[q].get_evaluation_sample() for q in qs]
gens = [[cands.get(q, [""])[0]] for q in qs]
metrics, results, metadatas = codegen_metrics(samples, gens)
# results: idx -> [ [per-testcase bool/int per gen0], ... ] ; pass = all testcases True
res = {}
for i, q in enumerate(qs):
    gen0 = results.get(i, [[False]])[0]
    res[q] = all(t is True for t in gen0)
out = {"tag": tag,
       "pass@1": metrics.get("pass@1"),
       "pass_count": sum(res.values()),
       "per_q": res}
json.dump(out, open("%s/van-%s-graded.json" % (RES, tag), "w"), indent=1, default=str)
print("PASS_COUNT", out["pass_count"], "/", len(res), "pass@1", out["pass@1"])
print("FAILED:", [q for q, v in res.items() if not v])
