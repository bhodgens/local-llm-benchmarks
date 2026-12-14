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
argv = [f"{bin}/llama-bench", "-m", c["model"], "-ngl", "99",
        "-fa", "1", "-p", "512", "-n", "128", "-r", "2", "-o", "json"]
ex = c.get("extra", [])
# translate serving extras llama-bench understands
if "--n-cpu-moe" in ex:
    argv += ["--n-cpu-moe", ex[ex.index("--n-cpu-moe") + 1]]
if "--fit" in ex:
    argv += ["--fit", ex[ex.index("--fit") + 1]]
argv += ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
if c.get("ctx"):
    pass  # llama-bench sizes its own context; lane ctx parity noted at collection
print("RUN", " ".join(argv), flush=True)
out = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=3000)
res = out.stdout.strip().splitlines()
if not res:
    print("NO_OUTPUT", out.stderr[-400:], flush=True); sys.exit(1)
d = json.loads(res[0])
print(f"PP512 {d.get('pp512')}  TG128 {d.get('tg128')}  for {key}", flush=True)
json.dump({"pp512": d.get("pp512"), "tg128": d.get("tg128"), "model_file": c["model"],
           "gpu": env.get("CUDA_VISIBLE_DEVICES", "?"), "lane": lane},
          open(f"/tmp/pp_probe_{key}.json", "w"), indent=1)
EOF
