#!/usr/bin/env bash
# jobd job on SOCRATES (3060 lease for user-sim): house quality legs (LCB 75 +
# tau2 airline/15/s42) against a REMOTE OpenAI-compat endpoint on borg via ssh -L.
# Env (set by submitter via `env` in command):
#   AGENT_PORT_BORG (borg-side port), LANE_NAME, LANE_DISPLAY, LCB_ALIAS (registered),
#   MODEL_Q (served model id), DONE_MARKER (path on borg to touch at end),
#   EFFORT_LOW (1 -> LCB_INKLING_EFFORT_LOW), ETE (1 -> export LCB_DISABLE_THINKING)
set -uo pipefail
APORT="${AGENT_PORT_BORG:?}"
LANE_NAME="${LANE_NAME:?}"; LANE_DISPLAY="${LANE_DISPLAY:?}"; MODEL_Q="${MODEL_Q:?}"
DONE_MARKER="${DONE_MARKER:-}"
TUN=18098; SIMPORT=18095
SIM_BIN=/var/tmp/llms/rel-b13171/llama-b13171/llama-server
SIM_MODEL=/home/files/llms/LFM2.5-8B-A1B-Clean-RealWorld-v2-Q4_K_M.gguf
LOGS=/tmp/coding-bench/logs; mkdir -p $LOGS
export PATH="/home/caimlas/.local/bin:$PATH"
NO_PROXY="127.0.0.1,localhost,10.9.8.72"; export NO_PROXY no_proxy
cleanup() { [ -n "${TUNPID:-}" ] && kill $TUNPID 2>/dev/null; [ -n "${SIMPID:-}" ] && kill $SIMPID 2>/dev/null; [ -n "${PROXID:-}" ] && kill $PROXID 2>/dev/null; sleep 2; echo CLEANUP_DONE; }
trap cleanup EXIT
# ---- tunnel ----
for i in $(seq 1 20); do
  ssh -o ConnectTimeout=10 -o BatchMode=yes -o ExitOnForwardFailure=yes -N -L ${TUN}:127.0.0.1:${APORT} borg 2>>$LOGS/${LANE_NAME}_tunnel.err &
  TUNPID=$!
  sleep 3
  curl -s -m 5 "http://127.0.0.1:${TUN}/v1/models" | grep -qi "${MODEL_Q}" && { echo TUNNEL_UP; break; }
  kill $TUNPID 2>/dev/null; TUNPID=""; echo "tunnel retry $i"
done
[ -n "${TUNPID:-}" ] || { echo TUNNEL_FAIL; exit 4; }
# ---- sim on leased 3060 ----
source /home/caimlas/llm-benchmarks/scripts/gpu_index.sh
IDX=$(gpu_index "RTX 3060"); GOT="${CUDA_VISIBLE_DEVICES:-}"
[ -n "$GOT" ] && [ "$GOT" != "$IDX" ] && { echo "LEASE_MISMATCH got=$GOT want=$IDX"; exit 1; }
export CUDA_VISIBLE_DEVICES="$IDX"; echo "[pin] 3060 idx $IDX"
LD_LIBRARY_PATH=/var/tmp/llms/rel-b13171/llama-b13171 "$SIM_BIN" -m "$SIM_MODEL" -ngl 99 -fa on \
  --port $SIMPORT --host 127.0.0.1 -c 16384 --parallel 2 > $LOGS/${LANE_NAME}_sim.log 2>&1 &
SIMPID=$!
for i in $(seq 1 120); do curl -s -m 3 http://127.0.0.1:$SIMPORT/health 2>/dev/null | grep -q '"ok"' && break; sleep 3; done
curl -s -m 5 http://127.0.0.1:$SIMPORT/health || { echo SIM_NOT_UP; exit 5; }
echo SIM_UP
# ---- model-rewrite proxy (strict engines reject alias ids) ----
PROXY_PORT=18099
BACKEND_PORT=$TUN REAL_MODEL="$MODEL_Q" PROXY_PORT=$PROXY_PORT FORCE_ENABLE_THINKING="${FORCE_ENABLE_THINKING:-0}" nohup /home/caimlas/bench-venv/bin/python \
  /home/caimlas/llm-benchmarks/scripts/model_rewrite_proxy.py > $LOGS/${LANE_NAME}_proxy.log 2>&1 &
PROXID=$!
sleep 2
curl -s -m 5 "http://127.0.0.1:${PROXY_PORT}/v1/models" >/dev/null || { echo PROXY_FAIL; kill $PROXID; exit 6; }
echo PROXY_UP $PROXY_PORT
# ---- legs ----
export AGENT_BASE_OVERRIDE="http://127.0.0.1:${PROXY_PORT}/v1" LANE_NAME LANE_DISPLAY MODEL_Q
[ "${EFFORT_LOW:-0}" = 1 ] && export LCB_INKLING_EFFORT_LOW=1
[ "${ETE:-1}" = 1 ] && export LCB_DISABLE_THINKING=1
if [ "${TAU2_ONLY:-0}" != 1 ]; then
OPENAI_KEY=none OPENAI_API_KEY=none /home/caimlas/bench-venv/bin/python \
  /home/caimlas/llm-benchmarks/scripts/lane_inkling_lucebox_borg.py lcb 2>&1 | tee $LOGS/${LANE_NAME}_lcb_out.log
fi
OPENAI_KEY=none OPENAI_API_KEY=none /home/caimlas/bench-venv/bin/python \
  /home/caimlas/llm-benchmarks/scripts/lane_inkling_lucebox_borg.py tau2 2>&1 | tee $LOGS/${LANE_NAME}_tau2_out.log
# ---- artifacts back to repo dirs ----
cp /tmp/coding-bench/${LANE_NAME}_lcb.json /tmp/coding-bench/${LANE_NAME}_tau2.json \
   /home/caimlas/llm-benchmarks/results/${OUT_DIR:-$LANE_NAME}/ 2>/dev/null || true
scp -o BatchMode=yes $LOGS/${LANE_NAME}_*.log borg:/home/caimlas/quality_logs/ 2>/dev/null || true
[ -n "$DONE_MARKER" ] && ssh -o BatchMode=yes borg "touch $DONE_MARKER" && echo MARKER_WRITTEN
echo QUALITY_LEGS_DONE $(date -u +%FT%TZ)
