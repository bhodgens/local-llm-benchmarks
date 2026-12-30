#!/usr/bin/env bash
# jobd iGPU lane (borg): Muse Glimmer 1.5 30B GSQ-RCO IQ3_S on strata-glimmer 0.1.94 hip-halo.
# Bypasses `strata launch` (control gate rejects GSQ packs: "add as Custom model API") — the
# engine binary loads them directly: validated live (READY, iq_repack 222/222, 13.63 GiB, DONE-line stats).
# stdio probe = maya_nc_probe.py NC_PROBE_FAMILY=glimmer (GEN <max_new> temperature=0 <ids-csv> grammar).
# Anchors: 3090 native-GSQ+DFlash2 1883/105; 3090 llama.cpp Q4_K 1451/47.6; V100 Q4_K 728/42.4.
set -uo pipefail
RUN=/home/caimlas/llm-benchmarks/results/glimmer-strata-igpu
EB=/home/caimlas/.local/share/strata/components/shapes/glimmer/engine/0.1.94-linux-x86_64-hip-halo/strata-glimmer
M=/home/caimlas/models/glimmer-gsq/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf
D=/home/caimlas/models/glimmer-gsq/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
PY=/home/caimlas/bench-venv/bin/python
[ -x "$PY" ] || PY=python3
P=/home/caimlas/llm-benchmarks/scripts/maya_nc_probe.py
mkdir -p "$RUN"
[ -x "$EB" ] || { echo ENGINE_MISSING; exit 4; }
[ -f "$M" ] || { echo PACK_MISSING; exit 4; }
export HIP_VISIBLE_DEVICES=0
export NC_PROBE_FAMILY=glimmer NC_PROBE_MAXID=200000 NC_PROBE_MAXCTX=131584 NC_PROBE_READY_S=1200
free -g | sed -n 2p

# arm 1: DFlash-2 draft (engine flags)
timeout 6600 env NC_PROBE_EXTRA="--draft $D --draft-k 7" $PY $P $EB $M glim-draft 512,2048,16384,131072 $RUN/probe_draft.json 2>&1 | tee $RUN/probe_draft.txt
R1=$?
pgrep -x strata-glimmer | xargs -r kill 2>/dev/null; sleep 10

# arm 2: plain
timeout 6600 $PY $P $EB $M glim-plain 512,2048,16384,131072 $RUN/probe_plain.json 2>&1 | tee $RUN/probe_plain.txt
R2=$?
pgrep -x strata-glimmer | xargs -r kill 2>/dev/null

$PY - "$RUN" <<'MEOF'
import json, sys
run = sys.argv[1]
def best(f):
    try:
        d = json.load(open(f))
        rows = [r for r in d.get('runs', []) if 'prefill_tps' in r]
        return next((r for r in rows if r['ctx'] == 16384), rows[-1] if rows else None)
    except Exception:
        return None
a, b = best(f"{run}/probe_draft.json"), best(f"{run}/probe_plain.json")
m = {"lane": "glimmer-strata-igpu", "date": "2026-12-28", "host": "borg",
     "gpu": "Strix iGPU gfx1151 (8060S UMA)",
     "engine": "strata-glimmer 0.1.94 hip-halo direct exec (Strata 0.2.44; control gate bypassed)",
     "model": "ISTA-DASLab Muse-Glimmer-1.5-30B-GSQ-RCO IQ3_S 12.52GB + dflash Q4_K 1.75GB",
     "head": "DFlash-2 --draft-k 7 (arm1) vs plain (arm2)",
     "protocol": "stdio DONE-line stats, greedy temp=0, cold unique filler"}
if a: m.update({"pp16k": round(a.get('prefill_tps',0),1), "decode_tps": a.get('decode_tps')})
if b: m.update({"plain_pp16k": round(b.get('prefill_tps',0),1), "plain_decode_tps": b.get('decode_tps')})
json.dump(m, open(f"{run}/manifest.json","w"), indent=1)
print("MANIFEST_WRITTEN", m)
MEOF
echo "ARMS rc=$R1/$R2"
echo LANE_DONE $(date -u +%FT%TZ)
