#!/usr/bin/env bash
# jobd iGPU lane (borg): Muse Glimmer 1.5 30B GSQ-RCO IQ3_S on strata-glimmer 0.1.94 hip-halo (gfx1151).
# Tweet-origin (DoomerTapes 2137561249323909164): Strata+Ora option; we use the Strata-blessed
# ISTA-DASLab GSQ-RCO pack instead (scan-recognized), same size class. DFlash-2 head A/B on/off.
# Anchor rows: 3090 native-GSQ 1935/63.5 nospec, 1883/105.0 draft; 3090 llama.cpp Q4_K 1451/47.6.
set -uo pipefail
RUN=/home/caimlas/llm-benchmarks/results/glimmer-strata-igpu
APP=/home/caimlas/strata0244
PACKDIR=/home/caimlas/models/glimmer-gsq
M=$PACKDIR/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf
D=$PACKDIR/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
P=/home/caimlas/llm-benchmarks/scripts/hy4_depth_probe_v2.py
PY=/home/caimlas/bench-venv/bin/python
[ -x "$PY" ] || PY=python3
PORT=18291
mkdir -p "$RUN"
[ -f "$M" ] || { echo PACK_MISSING; exit 4; }
ENG=$(ls $APP/components/engines/glimmer/strata* 2>/dev/null | head -1)
[ -n "$ENG" ] || { echo ENGINE_MISSING; exit 4; }
export HIP_VISIBLE_DEVICES=0
free -g | sed -n 2p

serve () { # $1 tag; rest: extra strata flags
  local tag=$1; shift
  $APP/bin/strata launch --family glimmer \
    --model-path "$M" --pack-path "$PACKDIR" --engine-path "$ENG" \
    --data-dir $APP/data --context 132128 --kv q8_0 \
    --vision off --port $PORT --no-api-key --yes --no-tui "$@" >$RUN/serve_$tag.log 2>&1 &
  local pid=$!
  for i in $(seq 1 240); do
    curl -s -m 3 http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break
    sleep 5
  done
  curl -s -m 3 http://127.0.0.1:$PORT/health >/dev/null 2>&1 || { echo BOOT_FAIL $tag; kill $pid 2>/dev/null; return 1; }
  echo READY $tag
}

# arm 1: DFlash-2 head ON
serve draft --drafting dflash2 || { pkill -f "port $PORT" 2>/dev/null; exit 5; }
timeout 6600 $PY $P $PORT draft 512,2048,16384,131072 $RUN/ladder_draft.json 2>&1 | tee $RUN/ladder_draft.txt | tail -6
pkill -f "port $PORT" 2>/dev/null; sleep 10

# arm 2: plain
serve plain --drafting off || { pkill -f "port $PORT" 2>/dev/null; exit 6; }
timeout 6600 $PY $P $PORT plain 512,2048,16384,131072 $RUN/ladder_plain.json 2>&1 | tee $RUN/ladder_plain.txt | tail -6
pkill -f "port $PORT" 2>/dev/null; sleep 5

$PY - "$RUN" <<'MEOF'
import json, sys
run = sys.argv[1]
def rows(f):
    try:
        d = json.load(open(f)); return d if isinstance(d, list) else d.get('runs', [])
    except Exception: return []
def at(rs, ctx):
    for r in rs:
        if r.get('ctx') == ctx and 'prefill_tps' in r: return r
    return None
a = rows(f"{run}/ladder_draft.json"); b = rows(f"{run}/ladder_plain.json")
m = {"lane": "glimmer-strata-igpu", "date": "2026-12-28", "host": "borg",
     "gpu": "Strix iGPU gfx1151 UMA", "engine": "strata-glimmer 0.1.94 hip-halo (Strata 0.2.44)",
     "model": "ISTA-DASLab Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S 12.52GB + dflash Q4_K 1.75GB",
     "protocol": "hy4_depth_probe_v2 client-side"}
for tag, rs in (("draft", a), ("plain", b)):
    for ctx in (2048, 16384, 131072):
        r = at(rs, ctx)
        if r: m[f"{tag}_pp{ctx}"] = r['prefill_tps']; m[f"{tag}_dec{ctx}"] = r['decode_tps']
json.dump(m, open(f"{run}/manifest.json","w"), indent=1)
print("MANIFEST_WRITTEN", m)
MEOF
echo LANE_DONE $(date -u +%FT%TZ)
