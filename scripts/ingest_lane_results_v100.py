#!/usr/bin/env python3
"""Ingest master-lane sidecar into progress.json (both copies) and regenerate report.html.
Row schema mirrors existing entries (decode_tps, prompt_tps, livecodebench/humaneval/tau2 dicts)."""
import json, os, re, glob, shutil, subprocess

SIDECAR = json.load(open("/tmp/bench_lanes/results.json"))
P1 = "/tmp/coding-bench/progress.json"
P2 = "/home/caimlas/llm-benchmarks/benchmarks/v100-2026-09/progress.json"

def speed_from_raw(pattern):
    rows = {}
    for f in sorted(glob.glob(f"/tmp/bench_lanes/bench_raw_*{pattern}*.txt")):
        for line in open(f):
            m = re.search(r"\|\s*(pp(\d+)|tg(\d+))\s*\|\s*([\d.]+)\s*±", line)
            if m: rows[m.group(1)] = float(m.group(4))
    return rows

def lcb_score(display_name):
    """LCB writes under output/<display name>/Scenario*1_0.0_eval.json"""
    d = f"/home/caimlas/git/LiveCodeBench/output/{display_name}"
    f = os.path.join(d, "Scenario.codegeneration_1_0.0_eval.json")
    if os.path.exists(f):
        try:
            return json.load(open(f))[0].get("pass@1")
        except Exception: pass
    return None

def he_score(tag):
    f = f"/home/caimlas/llm-benchmarks/results/humaneval_{tag}.jsonl"
    if os.path.exists(f):
        last = None
        for line in open(f):
            try:
                d = json.loads(line)
                if "humaneval_pass@1" in d: last = d["humaneval_pass@1"]
            except Exception: pass
        return last
    return None

HETAG = {"ling": "ling32-iq1s", "bonsai": "bonsai25-ptq1", "sensenova": "sensenova-loop9b"}

# engine/quant metadata per new model
SPEC = {
 "ling": dict(name="Ling-3.2-air IQ1_S (V100)", raw="Ling-3.2-air-IQ1_S", alias_frag="ling32-air-iq1s-v100",
              extra=dict(engine="llama.cpp upstream d35dc4d", quant="IQ1_S", size_gib=27.75)),
 "bonsai": dict(name="Bonsai-2.5-27B PTQ1_0 (V100)", raw="Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", alias_frag="bonsai25-ptq1-v100",
              extra=dict(engine="PrismML llama.cpp 12218", quant="PTQ1_0", size_gib=5.58)),
 "sensenova": dict(name="SenseNova-Loop-9B Q4_K_M (V100)", raw="SenseNova-Loop-9B-Q4_K_M", alias_frag="sensenova-loop9b-q4km-v100",
              extra=dict(engine="OpenSenseNova llama.cpp 24ea7bb", quant="Q4_K_M", size_gib=5.42)),
 "ninfer": dict(name="Inkling-2-Mini Q8 (NInfer V100)", raw=None, alias_frag="ninfer",
              extra=dict(engine="NInfer 0.19.0", quant="q8 .ninfer", size_gib=22.3)),
}

def build_row(key, res):
    sp = SPEC[key]
    raw = speed_from_raw(sp["raw"]) if sp["raw"] else {}
    if not raw and isinstance(res.get("speed"), list):
        raw = {r["test"]: r["tps"] for r in res["speed"]}
    # ninfer results nest speed under plain/dspark
    if key == "ninfer":
        raw = {"tg128": (res.get("plain") or {}).get("decode_tps")}
    # tau2 may live only in logs (stale sidecar races); read authoritative log lines
    if res.get("tau2") is None and os.path.exists("/tmp/bench_lanes/repair.log"):
        m = re.search(rf"tau2 local/{re.escape(sp['alias_frag'])}[^:]*: reward=([\d.]+)", open("/tmp/bench_lanes/repair.log").read())
        if m: res["tau2"] = float(m.group(1))
    row = {
        "name": sp["name"],
        "status": "complete",
        "gpu": "V100",
        "decode_tps": raw.get("tg128") or (res.get("dspark") or {}).get("decode_tps_est") or (res.get("mtp_tg_est")),
        "prompt_tps": raw.get("pp512"),
        "prompt_tps_8192": raw.get("pp8192"),
        "livecodebench": {"pass_at_1": res.get("lcb_full") if res.get("lcb_full") is not None else lcb_score(sp["name"]), "sanity_25": res.get("lcb_sanity25"), "slice": "75q release_latest codegen"},
        "humaneval": {"pass_at_1": res.get("humaneval") if res.get("humaneval") is not None else he_score(HETAG.get(key,"")), "slice": "60q exec-scored"},
        "tau2": {"reward": res.get("tau2"), "domain": "airline", "tasks": 15},
        **sp["extra"],
        "notes": [],
    }
    has_data = row["decode_tps"] or (row["livecodebench"]["pass_at_1"]) or row["humaneval"]["pass_at_1"] or row["tau2"]["reward"]
    if res.get("error") and not has_data: row["status"] = "failed"; row["notes"].append(str(res["error"]))
    elif res.get("error"): row["notes"].append(f"leg aborted mid-way ({res['error']}); remaining scores from repair runs")
    if res.get("mtp_tg_est"): row["decode_tps_mtp"] = res["mtp_tg_est"]
    return row

def inkling_rows():
    """Fold orphaned intake sidecar + fork bench into proper rows."""
    intake = json.load(open("/home/caimlas/llm-benchmarks/results/intake_inkling2_20261121-000710.json"))
    fork = {"Inkling-2-Mini Q8_0 (V100)": 48.23, "Inkling-2-Mini IQ4_NL (V100)": 56.16}
    fpp = {"Inkling-2-Mini Q8_0 (V100)": 1510.09, "Inkling-2-Mini IQ4_NL (V100)": 1516.38}
    rows = []
    for name, r in intake.items():
        lcb = (r.get("lcb") or {}).get("pass_at_1")
        he = (r.get("humaneval") or {}).get("pass_at_1")
        t2 = (r.get("tau2") or {}).get("tau2_reward")
        rows.append({
            "name": name + " [intake]",
            "status": "complete",
            "engine": "llama.cpp upstream (intake 2026-11-21)",
            "decode_tps": (r.get("speed") or {}).get("decode_tps"),
            "decode_tps_fork": fork.get(name),
            "prompt_tps_fork": fpp.get(name),
            "livecodebench": {"pass_at_1": lcb, "slice": "75q release_latest codegen"},
            "humaneval": {"pass_at_1": he, "slice": "60q exec-scored"},
            "tau2": {"reward": t2, "domain": "airline", "tasks": 15},
            "notes": ["upstream build had -ub32 corruption on >6.3K prompts; tau2 Q8 score is a floor",
                      "fork = carl0sfelipe inkling2-speed (2eb2530ec), sm_70"],
        })
    # thinking-off LCB rerun for Q8 (0.80, from /tmp/lcb_v100_inkling_noreason.log run)
    rows.append({
        "name": "Inkling-2-Mini Q8_0 no-reasoning (V100)",
        "status": "complete",
        "engine": "llama.cpp upstream, thinking off",
        "livecodebench": {"pass_at_1": 0.80, "slice": "75q release_latest codegen"},
        "notes": ["LCB rerun with reasoning_effort=none, score 0.8"],
    })
    return rows

for path in (P1, P2):
    d = json.load(open(path))
    models = d.get("models", [])
    for row in inkling_rows():
        idx2 = {m.get("name"): i for i, m in enumerate(models)}
        if row["name"] in idx2: models[idx2[row["name"]]] = row
        else: models.append(row)
    idx = {m.get("name"): i for i, m in enumerate(models)}
    for key in ("ling", "bonsai", "sensenova", "ninfer"):
        if key not in SIDECAR: continue
        res = SIDECAR[key]
        if isinstance(res, dict) and set(res.keys()) <= {"error"} and "error" in res:
            continue
        row = build_row(key, res)
        if row["name"] in idx:
            models[idx[row["name"]]] = row
        else:
            models.append(row)
    d["models"] = models
    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    print(f"updated {path}: {len(models)} rows")

r = subprocess.run(["/home/caimlas/bench-venv/bin/python", "/home/caimlas/llm-benchmarks/scripts/generate_report.py"],
                   capture_output=True, text=True, timeout=600)
print("report gen rc:", r.returncode, r.stdout[-300:], r.stderr[-300:])
for n in ("Ling-3.2", "Bonsai-2.5", "SenseNova", "NInfer"):
    c = open("/home/caimlas/llm-benchmarks/report.html").read().count(n)
    print(f"report.html mentions {n!r}: {c}")
