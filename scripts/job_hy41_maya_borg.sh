#!/usr/bin/env bash
# jobd iGPU lane (execs on borg): Hy4.1-flash Maya-XS on maya-hy4 HIP gfx1151.
# Engine bet from engine research (skill ref hy41-flash-engine-ranking): vendor
# Gorgon-Halo rows ~67 plain / ~80 tg DFly2-drafted, ~1,000 pp @2K. Anchor: our
# Hy4 SQ-64 row 629 pp / 25.5 tg same iGPU. R9700 absent (OCuLink dock) -> iGPU-only.
set -uo pipefail
RUN=/home/caimlas/llm-benchmarks/results/hy41-maya-igpu
ENGINE=/home/caimlas/git/project-maya/buildhip/maya-hy4
PACK=/home/caimlas/models/hy41-maya/maya-hy4
PY=/home/caimlas/bench-venv/bin/python
[ -x "$PY" ] || PY=python3
P=/home/caimlas/llm-benchmarks/scripts/maya_nc_probe.py
mkdir -p "$RUN"
[ -x "$ENGINE" ] || { echo ENGINE_MISSING; exit 4; }
[ -f "$PACK/hy4.txt" ] || { echo PACK_MISSING; exit 4; }
free -g | sed -n 2p
export NC_PROBE_FAMILY=hy4 NC_PROBE_MAXID=120800 NC_PROBE_MAXCTX=132128 NC_PROBE_READY_S=1200
EXTRA="--gpus 0"

# arm 1: DFly2.1 drafted (vendor's headline config). Flags must ride NC_PROBE_EXTRA (probe drops positionals)
timeout 7000 env NC_PROBE_EXTRA="$EXTRA" NC_PROBE_DRAFT=dfly2 $PY $P $ENGINE $PACK hy41-dfly2 512,2048,16384,131072 $RUN/probe_dfly2.json 2>&1 | tee $RUN/probe_dfly2.txt
R1=$?
pgrep -x maya-hy4 | xargs -r kill 2>/dev/null; sleep 10

# arm 2: plain decode
timeout 7000 env NC_PROBE_EXTRA="$EXTRA" $PY $P $ENGINE $PACK hy41-plain 512,2048,16384,131072 $RUN/probe_plain.json --drafting-off 2>&1 | tee $RUN/probe_plain.txt
R2=$?
pgrep -x maya-hy4 | xargs -r kill 2>/dev/null

$PY - "$RUN" <<'MEOF'
import json, os, sys
run = sys.argv[1]
def best(f):
    try:
        d = json.load(open(f))
        rows = [r for r in d.get('runs', []) if 'prefill_tps' in r]
        top = next((r for r in rows if r['ctx'] == 16384), rows[-1] if rows else None)
        return top
    except Exception:
        return None
a, b = best(f"{run}/probe_dfly2.json"), best(f"{run}/probe_plain.json")
m = {"lane": "hy41-maya-igpu", "date": "2026-12-27", "host": "borg", "gpu": "Strix iGPU gfx1151 (8060S UMA)",
     "engine": "maya-hy4 v1.2.x HIP gfx1151 (mw00/project-maya buildhip), pack Xylolabs... peasantsmith Hy4.1-Flash-Maya-XS IQ2_XXS + shared Engram FP8 (SSD-streamed) + mmproj",
     "model": "tencent/Hy4.1-flash 220B (12B active) via peasantsmith Maya-XS 105.7GB set, sha256-verified",
     "head": "DFly2.1 --draft 7 (arm1) vs plain (arm2)", "protocol": "stdio engine stats lines, greedy single stream, cold unique filler"}
if a: m.update({"pp16k": a.get('prefill_tps'), "decode_tps": a.get('decode_tps')})
if b: m.update({"plain_pp16k": b.get('prefill_tps'), "plain_decode_tps": b.get('decode_tps')})
json.dump(m, open(f"{run}/manifest.json", "w"), indent=1)
print("MANIFEST_WRITTEN", m.get("pp16k"), m.get("decode_tps"), "| plain", m.get("plain_pp16k"), m.get("plain_decode_tps"))
MEOF
echo "ARMS rc=$R1/$R2"
echo LANE_DONE $(date -u +%FT%TZ)
