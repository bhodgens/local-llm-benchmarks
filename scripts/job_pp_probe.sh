#!/bin/bash
# jobd wrapper: llama-bench pp512/tg128 speed probe for a lane config (CPU-only launcher;
# requires the jobd GPU lease -> CUDA_VISIBLE_DEVICES is set by the broker).
# Usage: job_pp_probe.sh <lane.json> <result-key>
set -e
LANE="$1"; KEY="$2"
BIN=/var/tmp/llms/rel-b13171/llama-b13171
/home/caimlas/bench-venv/bin/python - "$LANE" "$KEY" "$BIN" <<'EOF'
import json, subprocess, sys, os, re
lane, key, bin = sys.argv[1], sys.argv[2], sys.argv[3]
c = json.load(open(lane))
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = c.get("lib", bin) + ":" + env.get("LD_LIBRARY_PATH", "")
# honour the lane's visible-device convention; jobd exports CVD but nested python
# heredocs have lost it before — pin explicitly from the lane config. cva may be a
# NAME (post-reboot indexes shuffle) -> resolve via gpu_index.sh semantics.
if "cva" in c:
    v = str(c["cva"])
    if not v.isdigit():
        import subprocess as _sp
        out = _sp.run(["bash","/home/caimlas/llm-benchmarks/scripts/gpu_index.sh",v],
                      capture_output=True, text=True).stdout.strip()
        if not out.isdigit():
            print("GPU_RESOLVE_FAIL", v); sys.exit(1)
        v = out
    got = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if got and got != v:
        print(f"LEASE_MISMATCH: jobd gave idx {got}, lane wants {c['cva']} (idx {v})"); sys.exit(1)
    env["CUDA_VISIBLE_DEVICES"] = v
argv = [f"{bin}/llama-bench", "-m", c["model"], "-ngl", "99",
        "-fa", "1", "-p", "512", "-n", "128", "-r", "2", "-o", "json"]
ex = c.get("extra", [])
# translate serving extras llama-bench understands
if "--n-cpu-moe" in ex:
    argv += ["--n-cpu-moe", ex[ex.index("--n-cpu-moe") + 1]]
# NOTE: --fit is serving-only; llama-bench rejects it (invalid parameter -> help dump)
argv += ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
if c.get("ctx"):
    pass  # llama-bench sizes its own context; lane ctx parity noted at collection
print("RUN", " ".join(argv), flush=True)
out = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=3000)
# b13171 -o json emits long-form array: {n_prompt|n_gen, avg_ns, avg_ts}
import statistics
txt = out.stdout
dec = json.JSONDecoder()
arr = None
i = txt.find("[")
if i >= 0:
    try: arr = dec.decode(txt[i:])
    except Exception: arr = None
if arr is None:  # fall back to scanning objects (short form)
    arr = []
    i = 0
    while i < len(txt):
        if txt[i] == "{":
            try:
                obj, j = dec.raw_decode(txt, i)
                arr.append(obj); i = j; continue
            except Exception: pass
        i += 1
def mean_metric(kind, ntok):
    vals = []
    for e in arr:
        if not isinstance(e, dict): continue
        if e.get(kind) == ntok:
            if "avg_ts" in e: vals.append(e["avg_ts"])
            elif "avg_ns" in e: vals.append(ntok / (e["avg_ns"] * 1e-9))
        # short form
        if kind == "n_prompt" and f"pp{ntok}" in e: vals.append(e[f"pp{ntok}"])
        if kind == "n_gen" and f"tg{ntok}" in e: vals.append(e[f"tg{ntok}"])
    return round(statistics.mean(vals), 2) if vals else None
pp = mean_metric("n_prompt", 512)
tg = mean_metric("n_gen", 128)
if pp is None and tg is None:
    print("NO_JSON rc=", out.returncode, "stderr:", out.stderr[-500:],
          "stdout head:", txt[:300], flush=True); sys.exit(1)
print(f"PP512 {pp}  TG128 {tg}  for {key}", flush=True)
json.dump({"pp512": pp, "tg128": tg, "model_file": c["model"],
           "gpu": env.get("CUDA_VISIBLE_DEVICES", "?"), "lane": lane},
          open(f"/tmp/pp_probe_{key}.json", "w"), indent=1)
EOF
