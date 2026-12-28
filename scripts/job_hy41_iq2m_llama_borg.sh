#!/usr/bin/env bash
# jobd iGPU lane (borg): Hy4.1 IQ2_M (Xylolabs, 85.6GB) on llama.cpp HIP (lcpp-hy4-build)
# + DFly2.1-Q8_0 drafter. First-party data point: zero published tok/s for this combo.
# Same ladder/arms style as job_hy41_maya_borg.sh for direct engine-vs-engine compare.
set -uo pipefail
RUN=/home/caimlas/llm-benchmarks/results/hy41-iq2m-llama-igpu
BIN=/home/caimlas/lcpp-hy4-build/bin
M=/home/caimlas/models/hy41/Hy4.1-flash-IQ2_M-00001.gguf   # pair resolves via -of naming
D=/home/caimlas/models/hy41/Hy4.1-flash-DFly2.1-Q8_0.gguf
P=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe_v2.py
PY=/home/caimlas/bench-venv/bin/python
[ -x "$PY" ] || PY=python3
PORT=8177
mkdir -p "$RUN"
free -g | sed -n 2p
export HIP_VISIBLE_DEVICES=0 GGML_CUDA_ENABLE_UNIFIED_MEMORY=1

serve () { # $1 tag, rest: extra flags
  local tag=$1; shift
  $BIN/llama-server -m $M -c 132128 -ngl 99 --host 127.0.0.1 --port $PORT \
    -fa on --temp 0 --no-mmproj "$@" >$RUN/serve_$tag.log 2>&1 &
  local pid=$!
  for i in $(seq 1 240); do
    curl -s -m 3 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q ok && break
    sleep 5
  done
  curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q ok || { echo BOOT_FAIL $tag; kill $pid 2>/dev/null; return 1; }
  echo READY $tag
}

# arm 1: DFly2.1 speculative
serve dfly --spec-type draft-dflash2 --spec-draft-model $D --spec-draft-n-max 7 || { pgrep -f "port $PORT" | xargs -r kill; exit 5; }
timeout 6800 $PY $P $PORT dfly 512,2048,16384,131072 $RUN/ladder_dfly.json 2>&1 | tee $RUN/ladder_dfly.txt | tail -6
pgrep -f "port $PORT" | xargs -r kill; sleep 12

# arm 2: plain
serve plain || { pgrep -f "port $PORT" | xargs -r kill; exit 6; }
timeout 6800 $PY $P $PORT plain 512,2048,16384,131072 $RUN/ladder_plain.json 2>&1 | tee $RUN/ladder_plain.txt | tail -6
pgrep -f "port $PORT" | xargs -r kill; sleep 5

$PY - "$RUN" <<'MEOF'
import json, sys
run = sys.argv[1]
def pick(f, ctx=16384):
    try:
        d = json.load(open(f)); rows = d if isinstance(d, list) else d.get('runs', d.get('ladder', []))
        for r in rows:
            if r.get('ctx') == ctx or r.get('n') == ctx: return r
        return rows[-1] if rows else None
    except Exception:
        return None
a, b = pick(f"{run}/ladder_dfly.json"), pick(f"{run}/ladder_plain.json")
m = {"lane": "hy41-iq2m-llama-igpu", "date": "2026-12-27", "host": "borg",
     "gpu": "Strix iGPU gfx1151 UMA", "engine": "llama.cpp HIP lcpp-hy4-build + DFly2.1-Q8_0 drafter",
     "model": "Xylolabs Hy4.1-flash IQ2_M 85.6GiB", "protocol": "hy4_depth_probe_v2 (client-side)"}
if a: m["dfly"] = a
if b: m["plain"] = b
json.dump(m, open(f"{run}/manifest.json","w"), indent=1)
print("MANIFEST_WRITTEN", a, b)
MEOF
echo LANE_DONE $(date -u +%FT%TZ)
