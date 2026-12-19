#!/usr/bin/env bash
# V100 Strata dormant-switch A/B sweep (task #6). ONE jobd lease, ONE server.
# Base lane = lanes/strata-photon-stock.json (q4_lite sm_70, MTP --spec 3, parallel 2).
# The switch(es) go in via the lane "env" dict -> serve/server.py child_env
# (line ~4431: cfg["env"] wins over inherited env) -> engine process.
# Harness = scripts/photon_probe.py (the same one that produced the stock baseline
# rows 1,334/1,887/1,675 @12K/131K/262K + SPEED short-decode leg), so deltas are
# like-for-like.
# Usage: job_v100_switch_ab.sh <tag> [STRATA_X=1 ...]
set -e
TAG="${1:?tag required}"; shift || true
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
REPO=/home/caimlas/llm-benchmarks
OUT=$REPO/results/v100-switch-sweep
mkdir -p "$OUT"
# port spread from tag hash, avoids collision inside the sweep family
PORT=$(( 18200 + $(printf '%s' "$TAG" | cksum | cut -d' ' -f1) % 90 ))
# lease guard: this sweep only runs on the Tesla (V100); fail fast on a mismatch
WANT=$(gpu_index Tesla)
GOT="${CUDA_VISIBLE_DEVICES:-}"
if [ -n "$GOT" ] && [ "$GOT" != "$WANT" ]; then
  echo "LEASE_MISMATCH: jobd gave idx $GOT but sweep needs Tesla (idx $WANT)"; exit 1
fi
export CUDA_VISIBLE_DEVICES="$WANT"
LANE="$OUT/lane_$TAG.json"
ENVS_JSON=$(/home/caimlas/bench-venv/bin/python -c '
import json,sys
d={}
for a in sys.argv[1:]:
    k,v=a.split("=",1); d[k]=v
print(json.dumps(d))' "$@")
/home/caimlas/bench-venv/bin/python - "$REPO/lanes/strata-photon-stock.json" "$LANE" "$ENVS_JSON" "$TAG" "$PORT" <<'EOF'
import json, sys
base, outp, envs, tag, port = sys.argv[1:6]
c = json.load(open(base))
c["env"] = json.loads(envs)
c["port"] = int(port)
c["model_name"] = f"qwen4-gsq-sw-{tag}"
json.dump(c, open(outp, "w"), indent=1)
print("LANE", outp, "env", c["env"], "port", port, flush=True)
EOF
RUNLOG=$OUT/probe_${TAG}_$(date +%s).log
export PHOTON_ENGINE="/home/caimlas/bench-venv/bin/python -m serve.server"
export PHOTON_ARGS="$(/home/caimlas/bench-venv/bin/python -c "import json;print(json.dumps(['--engine','strata','--config','$LANE']))")"
export PHOTON_PORT=$PORT
export PHOTON_CWD=/ssd/builds/photon/strata-pr/terminal
export PHOTON_CTXS=512,12288,131072,262144   # 512 rung = canonical pp512 (streamed, same harness)
export PHOTON_LOG=$RUNLOG
export PHOTON_HEALTH_OUT=$OUT/health_$TAG.json
export PYTHONPATH=/ssd/builds/photon/strata-pr/terminal
cd /ssd/builds/photon/strata-pr/terminal
/home/caimlas/bench-venv/bin/python $REPO/scripts/photon_probe.py 2>&1 | tee "$OUT/probe_${TAG}.out"
# arm proof: engine saw the switch (its own banner) — capture, don't hard-gate;
# a silent switch is documented in the matrix as "no engine-side acknowledgement"
grep -iE "STRATA_[A-Z0-9_]+|v70|peer|wmma|verify device|token-split|side stream" "$RUNLOG" \
  | head -30 > "$OUT/armproof_${TAG}.txt" || true
cp "$RUNLOG" "$OUT/engine_${TAG}.log" 2>/dev/null || true
# teardown: the probe terminates its child; jobd cleanup_orphans covers the group.
# lane-scoped kill only — NEVER pkill by engine exe path (would touch sibling units' processes).
pkill -9 -f "serve.server --engine strata --config $LANE" 2>/dev/null || true
sleep 5
pgrep -af "$LANE" > "$OUT/leaked_procs_${TAG}.txt" 2>/dev/null || true
echo SWEEP_TAG_DONE "$TAG" env="$ENVS_JSON" port="$PORT"
