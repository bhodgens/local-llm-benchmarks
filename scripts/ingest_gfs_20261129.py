#!/usr/bin/env python3
"""Ingest gfs_lane sidecar (/tmp/gfs_lane/results.json) into progress.json (both copies)."""
import json, os, re, subprocess

SIDE = json.load(open("/tmp/gfs_lane/results.json"))
P1 = "/tmp/coding-bench/progress.json"
P2 = "/home/caimlas/llm-benchmarks/benchmarks/v100-2026-09/progress.json"

SPEC = {
 "gigachat": dict(name="GigaChat4-37B-A4B Q4_K_M (V100)",
    extra=dict(engine="llama.cpp PR32767 (gigachat4) 12430", quant="Q4_K_M", size_gib=21.66, mtp_enabled=True)),
 "flint": dict(name="Flint UD-Q4_K_XL (V100)",
    extra=dict(engine="llama.cpp upstream master 918fe468d (12843)", quant="UD-Q4_K_XL", size_gib=23.33, mtp_enabled=False)),
 "sage": dict(name="Sage-A1.5 Q4_K_M (V100)",
    extra=dict(engine="llama.cpp upstream master 918fe468d (12843)", quant="Q4_K_M", size_gib=20.22, mtp_enabled=True)),
}

def bench_row(res):
    lb = (res.get("speed") or {}).get("llama_bench") or ""
    out = {}
    for m in re.finditer(r"\|\s*(pp512|tg128)\s*\|\s*([\d.]+)", lb):
        out[m.group(1)] = float(m.group(2))
    return out

def he_score(tag):
    f = f"/home/caimlas/llm-benchmarks/results/humaneval_{tag}_20261129.jsonl"
    if os.path.exists(f):
        for line in open(f):
            try:
                d = json.loads(line)
                if "humaneval_pass@1" in d: return d["humaneval_pass@1"]
            except Exception: pass
    return None

def build_row(key, res):
    sp = SPEC[key]
    raw = bench_row(res)
    probe = (res.get("speed") or {}).get("probe") or {}
    t2 = res.get("tau2") or {}
    row = {
        "name": sp["name"],
        "status": "complete",
        "gpu": "V100",
        "decode_tps": raw.get("tg128"),
        "prompt_tps": raw.get("pp512"),
        "prompt_tps_8192": (probe.get("prefill8k") or {}).get("tps"),
        "livecodebench": {"pass_at_1": (res.get("lcb") or {}).get("pass1"), "sanity_25": None,
                          "slice": "75q release_latest codegen"},
        "humaneval": {"pass_at_1": res.get("humaneval") if res.get("humaneval") is not None else he_score(key),
                      "slice": "60q exec-scored"},
        "tau2": {"reward": t2.get("reward"), "domain": "airline", "tasks": 15,
                 "passes": t2.get("passes")},
        **sp["extra"],
        "notes": [],
    }
    if probe.get("shallow_tps"): row["decode_tps_mtp_served"] = probe["shallow_tps"][0]
    if probe.get("deep_tps"): row["decode_tps_33k"] = probe["deep_tps"][0]
    if probe.get("draft_accept_pct") is not None: row["mtp_acceptance"] = probe["draft_accept_pct"]
    return row

NOTES = {
 "gigachat": ["arch gigachat4 NOT in master; PR #32767 build required (vendor recipe). MTP-3 draft verified live (accept 62.8% probe / 56.6% tau2)",
              "intake: 38.26B total / ~4.6B active (192e top-8+1 shared) matches A4B; 12 nextn tensors, nextn_predict_layers=1",
              "tau2 12/15 timeout vs CPU-mode user-sim (long reasoning turns); thinking suppression = chat_template_kwargs.reasoning=false",
              "report: results/intake_gigachat37b_flint_sage_20261129.md"],
 "flint": ["NO MTP tensors in GGUF — drafting n/a. intake: 39.79B total / ~2.82B active (256e top-6+2 shared, SW-513)",
           "LCB 53.3% well below SWE-V-74.2 marketing claim class; best prefill of session (2.66K pp512, 2.78K pp8K)",
           "template has no thinking switch (quality run thinking-ON-equivalent, native)",
           "report: results/intake_gigachat37b_flint_sage_20261129.md"],
 "sage": ["intake: 35.51B total / ~3.52B active (256e top-8, qwen35moe hybrid SSM) matches 35B-A3B; 4 nextn tensors, MTP-3 live",
          "fastest decode of session (114.9 tg128, 152 deep@26K served)",
          "tau2 0.000: 10 empty assistant turns + 8 timeouts (enable_thinking template routes poorly under suppression); HE 31.7% vs LCB 74.7% split — recommend thinking-ON rerun before fleet use",
          "report: results/intake_gigachat37b_flint_sage_20261129.md"],
}

for path in (P1, P2):
    if not os.path.exists(path):
        print("skip missing", path); continue
    d = json.load(open(path))
    models = d.get("models", [])
    idx = {m.get("name"): i for i, m in enumerate(models)}
    for key in ("gigachat", "flint", "sage"):
        if key not in SIDE: continue
        row = build_row(key, SIDE[key])
        row["notes"] = NOTES[key]
        if row["name"] in idx: models[idx[row["name"]]] = row
        else: models.append(row)
    d["models"] = models
    d["updated"] = "2026-11-29"
    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    print(f"updated {path}: {len(models)} rows")

r = subprocess.run(["/home/caimlas/bench-venv/bin/python", "/home/caimlas/llm-benchmarks/scripts/generate_report.py"],
                   capture_output=True, text=True, timeout=600)
print("report gen rc:", r.returncode, r.stdout[-200:], r.stderr[-200:])
html = open("/home/caimlas/llm-benchmarks/report.html").read()
for n in ("GigaChat4-37B", "Flint UD-Q4_K_XL", "Sage-A1.5"):
    print(f"report.html mentions {n!r}:", html.count(n))
