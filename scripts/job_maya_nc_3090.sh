#!/bin/bash
# Project Maya maya-nemochonk v1.2.39 (CUDA sm_86) on 3090: Maya-M IQ3_S 45.9GB pack.
# A/B vs strata-nemochonk canonical (62 pp / 21.9 tg promote-0).
# Arms SEQUENTIAL: MTP-auto (built-in inline MTP) then --drafting off.
# Probe: scripts/maya_nc_probe.py (engine stdio, own per-rung wall+READY guards).
set -u
ENGINE=${MAYA_ENGINE:-/home/caimlas/git/project-maya/build/maya-nemochonk}
M=/home/caimlas/models/nemochonk-maya/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf
OUT=${MAYA_OUT:-/home/caimlas/llm-benchmarks/results/maya-nc-3090}
mkdir -p $OUT
PY=/home/caimlas/bench-venv/bin/python
P=/home/caimlas/llm-benchmarks/scripts/maya_nc_probe.py
RESERVE=${MAYA_RESERVE_GB:-44}
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh || true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
echo "[pin] maya-nc arm runner on idx $CUDA_VISIBLE_DEVICES"

[ -x "$ENGINE" ] || { echo ENGINE_MISSING; exit 4; }
[ -f "$M" ] || { echo MODEL_MISSING; exit 4; }
ls /home/caimlas/models/nemochonk-maya/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00002-of-00002.gguf >/dev/null || { echo SHARD2_MISSING; exit 4; }

# arm 1: drafting auto (inline MTP + lookup)
timeout 5400 $PY $P $ENGINE $M ${MAYA_TAG:-maya-m}-mtpauto 512,2048,16384,131072 $OUT/probe_mtpauto.json 2>&1 | tee $OUT/probe_mtpauto.txt
R1=$?
pkill -f "maya-nemochonk --serve" 2>/dev/null; sleep 8

# arm 2: drafting off
timeout 5400 $PY $P $ENGINE $M maya-m-draftoff 512,2048,16384,131072 $OUT/probe_draftoff.json --drafting-off 2>&1 | tee $OUT/probe_draftoff.txt
R2=$?
pkill -f "maya-nemochonk --serve" 2>/dev/null; sleep 5

# lane manifest (speed leg) for ingest_lane_manifest.py
$PY - <<'PYX'
import json
def best(p, key):
    try:
        d = json.load(open(p)); rs = [r for r in d.get("runs", []) if "error" not in r]
        return rs
    except Exception:
        return []
mm = {}
a = best("/home/caimlas/llm-benchmarks/results/maya-nc-3090/probe_mtpauto.json", "")
b = best("/home/caimlas/llm-benchmarks/results/maya-nc-3090/probe_draftoff.json", "")
for rs, arm in ((a, "mtpauto"), (b, "draftoff")):
    for r in rs:
        mm[f"{arm}_pp_{r['ctx']}"] = r.get("prefill_tps")
        mm[f"{arm}_dec_{r['ctx']}"] = r.get("decode_tps")
m = {
  "name": "maya-nc-3090",
  "display": "NemoChonk-Nano-95B-A7B Maya-M IQ3_S (3090, project-maya maya-nemochonk v1.2.39)",
  "engine": "maya-nemochonk 0.1.0-dev+v1.2.39 (CUDA sm_86, self-built)",
  "gpu": "3090",
  "model": "Maya-M IQ3_S 2-shard GGUF (peasantsmith, sha256-verified)",
  "head": "built-in MTP + lookup (arm A=auto, arm B=off)",
}
# report fields: canonical pp512-analog + decode — 2048 rung decode + 512 rung pp, drafting-arm preferred
for k, arm in (("pp512", "mtpauto"), ("decode_tps", "mtpauto")):
    v = mm.get(f"{arm}_pp_512" if k == "pp512" else f"{arm}_dec_2048")
    if v: m[k] = v
m["ladder"] = {r["ctx"]: (r.get("prefill_tps"), r.get("decode_tps")) for r in (a + b)}
m["speed_extra"] = ["--kv-streaming auto (default), MTP auto vs off arms, --max-context 131072+512"]
m["recorded"] = __import__("time").strftime("%Y-%m-%dT%H:%M:%S+00:00", __import__("time").gmtime())
import os
os.makedirs("/tmp/coding-bench/lane_results", exist_ok=True)
json.dump(m, open("/tmp/coding-bench/lane_results/maya-nc-3090.json", "w"), indent=1)
print("MANIFEST_WRITTEN", {k: v for k, v in m.items() if k in ("pp512", "decode_tps")})
PYX
echo "ARMS rc=$R1/$R2"
[ $R1 -eq 0 ] || [ $R2 -eq 0 ] || { echo LANE_ABORT_BOTH; exit 3; }
echo LANE_DONE
