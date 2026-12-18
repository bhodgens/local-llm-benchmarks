#!/usr/bin/env bash
# jobd GPU job (execs on borg): ERNIE-5.5-Flash-Preview-HTR v3 depth ladder via
# vLLM-HTR v0.3.1 (pinned digest) ROOTFUL podman on the gfx1151 iGPU (renderD129).
# Head-ON (DSpark-5) vs head-OFF control; streamed cold-fill ladder 2K/16K/131K.
set -uo pipefail
RUN=/home/caimlas/ernie-lane/run
M=/home/caimlas/models/ERNIE-5.5-Flash-Preview-HTR
WS=/home/caimlas/ernie-lane/workspace
IMAGE=ghcr.io/hawgauto/vllm-htr@sha256:ecb15ba086dcfcf394bc4dccc9174d89b8a7f6af6f212c2d67e0cf6e74b47a08
PORT=8095
PY=/home/caimlas/photon/venv/bin/python
PROBE=/home/caimlas/llm-benchmarks/scripts/ernie_depth_probe.py
mkdir -p $RUN $WS/cache $WS/tmp
echo "=== PREFLIGHT $(date -u +%FT%TZ) host=$(hostname -s)"
free -g | head -2
df -h /home/caimlas | tail -1

# ---- gate: pack download complete (dl_done.txt written by job 647 wrapper) ----
for i in $(seq 1 240); do
  [ -f /home/caimlas/ernie-lane/dl_done.txt ] && break
  echo "WAIT_DL $i $(du -sh $M 2>/dev/null | cut -f1) $(date -u +%FT%TZ)"; sleep 30
done
[ -f /home/caimlas/ernie-lane/dl_done.txt ] || { echo "DL_NOT_DONE abort"; exit 2; }
# size floor + stability (pack ~107 GiB apparent)
prev=0
for i in $(seq 1 20); do
  cur=$(du -sb $M | cut -f1)
  [ "$cur" -gt 110000000000 ] && [ "$cur" = "$prev" ] && break
  prev=$cur; echo "WAIT_SIZE $cur $(date -u +%FT%TZ)"; sleep 30
done
cur=$(du -sb $M | cut -f1)
[ "$cur" -gt 105000000000 ] || { echo "PACK_TOO_SMALL $cur"; exit 3; }
[ -d $M/draft ] && [ -d $M/flashindexer ] || { echo "PACK_MISSING_DIRS"; exit 3; }
echo "PACK_OK bytes=$cur"
(cd $M && sha256sum --check SHA256SUMS.txt > $RUN/sha_target.log 2>&1; echo "SHA_TARGET rc=$?" ; tail -3 $RUN/sha_target.log | grep -v OK | head -5)
(cd $M/draft && sha256sum --check SHA256SUMS > $RUN/sha_draft.log 2>&1; echo "SHA_DRAFT rc=$?"; grep -v ": OK" $RUN/sha_draft.log | head -3)

# ---- image gate ----
sudo -n podman image exists "$IMAGE" || { echo "IMAGE_MISSING"; sudo -n podman pull "$IMAGE" > $RUN/pull2.log 2>&1 || { echo PULL_FAIL; exit 4; }; }

# ---- GTT gate: pack needs ~112 GiB GPU window; this box defaulted to 62.47 ----
gtt_check() { HIP_VISIBLE_DEVICES=1 $PY - <<EOF
import ctypes
hip = ctypes.CDLL("libamdhip64.so"); hip.hipInit(0); hip.hipSetDevice(0)
buf = ctypes.c_void_p(0)
ok = hip.hipMalloc(ctypes.byref(buf), ctypes.c_size_t(112*2**30)) == 0
if ok: hip.hipFree(buf)
print("YES" if ok else "NO")
EOF
}
GTT_OK=$(gtt_check)
echo "GTT_112G_ALLOC=$GTT_OK $(date -u +%FT%TZ)"
if [ "$GTT_OK" != "YES" ]; then
  echo "GTT too small; attempting amdttm reload (proven recipe this session)"
  sudo -n sh -c 'rmmod amdgpu 2>/dev/null; rmmod amddrm_ttm_helper 2>/dev/null; rmmod amdttm 2>/dev/null; modprobe amdttm pages_limit=32505856; modprobe amdgpu gttsize=126976 no_system_mem_limit=1; sleep 4'
  GTT_OK=$(gtt_check)
  echo "GTT_RETRY=$GTT_OK"
  [ "$GTT_OK" = "YES" ] || { echo "GTT_BLOCKED: 112GiB window unavailable on iGPU"; exit 7; }
fi

CNAME="ernie55_lane"
stopc() { sudo -n podman rm -f $CNAME >/dev/null 2>&1; sleep 10; }
cleanup() { stopc; echo CLEANUP_DONE; }
trap cleanup EXIT
stopc

serve() { # $1 = arm (headon|headoff)
  local arm=$1
  local SPEC=() CG="[1,2,4,8]"
  if [ "$arm" = headon ]; then
    SPEC=(--speculative-config "{\"method\":\"dspark\",\"model\":\"/model/draft\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\"}")
    CG="[1,5,6]"
  fi
  sudo -n podman run -d --name $CNAME \
    --memory=117g --memory-swap=117g \
    --security-opt seccomp=unconfined \
    --device=/dev/kfd --device=/dev/dri --group-add video --group-add render --ipc=host \
    -p ${PORT}:8000 \
    -v $WS:/workspace -v $M:/model:ro \
    -e TMPDIR=/tmp -e HIP_VISIBLE_DEVICES=1 \
    -e ERNIE_HTR_MOE_SPAD3=0 -e ERNIE_TABLE_FREE_ROPE=1 \
    -e PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.6 \
    -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
    -e ERNIE_DSPARK_DRAFT_FILTER=1 -e ERNIE_FLASHINDEXER_DECODE=1 \
    "$IMAGE" /model \
    --host 0.0.0.0 --port 8000 \
    --served-model-name ernie-5.5-flash \
    --trust-remote-code \
    --max-model-len 1048576 \
    --kv-cache-dtype nvfp4_ds_mla \
    --kv-cache-memory-bytes 4026531840 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 1 \
    --reasoning-parser ernie55 \
    -cc.mode=none -cc.cudagraph_capture_sizes="$CG" \
    "${SPEC[@]}" > $RUN/${arm}_cid.txt 2>&1
  local CID; CID=$(cat $RUN/${arm}_cid.txt)
  for i in $(seq 1 120); do   # up to 60 min, heartbeat every 30s
    if curl -s -m 5 http://127.0.0.1:$PORT/v1/models 2>/dev/null | grep -q ernie; then
      echo "SERVER_READY $arm cid=$CID polls=$i"; return 0
    fi
    sudo -n podman ps --format "{{.Status}}" --filter name=$CNAME | grep -qiE "exited|dead" && { echo "CONTAINER_DIED $arm"; sudo -n podman logs $CNAME > $RUN/${arm}_boot.log 2>&1; tail -30 $RUN/${arm}_boot.log; return 1; }
    echo "BOOT_WAIT $arm poll=$i $(free -g|awk 'NR==2{print "memfree="$3"G"}') $(date -u +%T)"; sleep 30
  done
  echo "BOOT_TIMEOUT $arm"; sudo -n podman logs $CNAME > $RUN/${arm}_boot.log 2>&1; tail -30 $RUN/${arm}_boot.log; return 1
}

grablog() { sudo -n podman logs $CNAME > $RUN/server_$1.log 2>&1; }

# ================= ARM 1: head-ON (DSpark-5) =================
echo "=== ARM1 head-on boot $(date -u +%FT%TZ)"
serve headon || { echo "HEADON_BOOT_FAIL"; grablog headon_partial; exit 5; }
sleep 5; grablog headon_boot
grep -aiE "dspark|speculative|draft" $RUN/headon_boot.log | head -15

echo "=== ARM1 smoke (head proof) $(date -u +%FT%TZ)"
curl -s -m 600 http://127.0.0.1:$PORT/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"ernie-5.5-flash","messages":[{"role":"user","content":"Count from 1 to 40, one per line."}],"max_tokens":64,"temperature":0,"top_k":1}' | head -c 700; echo
curl -s -m 15 http://127.0.0.1:$PORT/metrics | grep -aiE "spec_decode|draft" > $RUN/metrics_headon_prom.txt 2>&1; head -5 $RUN/metrics_headon_prom.txt
grablog headon
grep -aiE "accept|draft.*(rate|len)|spec" $RUN/server_headon.log | tail -10 > $RUN/accept_headon_pre.log; cat $RUN/accept_headon_pre.log

echo "=== ARM1 ladder early (512~pp512-equiv,2K,16K x2) $(date -u +%FT%TZ)"
$PY $PROBE $PORT head-on 512,2048,16384 $RUN/ladder_headon_early.json --reps 2 || echo PROBE1_PARTIAL
P131=99999
if [ -f $RUN/ladder_headon_early.json ]; then
P131=$($PY - <<EOF
import json
d=json.load(open("$RUN/ladder_headon_early.json"))
t=[r["ttft_s"] for r in d["runs"] if r.get("ctx")==16384 and r.get("ttft_s")]
print(int((sum(t)/len(t))*8*1.15) if t else 99999)
EOF
) || P131=99999
fi
echo "PROJ_131K_prefill_s=$P131"
if [ "$P131" -lt 2400 ]; then
  echo "=== ARM1 131K x1 $(date -u +%FT%TZ)"
  $PY $PROBE $PORT head-on 131072 $RUN/ladder_headon_131k.json --reps 1 || echo PROBE131_PARTIAL
else
  echo "SKIP_131K projection ${P131}s > 2400s"
fi
grablog headon
grep -aiE "accept|tok/step|draft" $RUN/server_headon.log | tail -20 > $RUN/accept_headon.log
cp $RUN/ladder_headon_early.json $RUN/ladder_headon.json
[ -f $RUN/ladder_headon_131k.json ] && $PY -c "
import json
a=json.load(open('$RUN/ladder_headon_early.json')); b=json.load(open('$RUN/ladder_headon_131k.json'))
a['runs'] += b['runs']; json.dump(a,open('$RUN/ladder_headon.json','w'),indent=1)"
stopc

# ================= ARM 2: head-OFF control =================
echo "=== ARM2 head-off boot $(date -u +%FT%TZ)"
serve headoff || { echo "HEADOFF_BOOT_FAIL"; grablog headoff_partial; exit 6; }
grablog headoff_boot
grep -aiE "speculative|dspark" $RUN/headoff_boot.log | head -3
echo "=== ARM2 smoke $(date -u +%FT%TZ)"
curl -s -m 600 http://127.0.0.1:$PORT/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"ernie-5.5-flash","messages":[{"role":"user","content":"Say OK."}],"max_tokens":8,"temperature":0,"top_k":1}' | head -c 400; echo
echo "=== ARM2 ladder early (512~pp512-equiv,2K,16K x2) $(date -u +%FT%TZ)"
$PY $PROBE $PORT head-off 512,2048,16384 $RUN/ladder_headoff.json --reps 2 || echo PROBE2_PARTIAL
if [ "$P131" -lt 2400 ]; then
  echo "=== ARM2 131K x1 $(date -u +%FT%TZ)"
  $PY $PROBE $PORT head-off 131072 $RUN/ladder_headoff_131k.json --reps 1 || echo PROBE131B_PARTIAL
  [ -f $RUN/ladder_headoff_131k.json ] && $PY -c "
import json
a=json.load(open('$RUN/ladder_headoff.json')); b=json.load(open('$RUN/ladder_headoff_131k.json'))
a['runs'] += b['runs']; json.dump(a,open('$RUN/ladder_headoff.json','w'),indent=1)"
fi
grablog headoff
grep -aiE "accept|tok/step|draft" $RUN/server_headoff.log | tail -10 > $RUN/accept_headoff.log
stopc
echo "=== LANE_DONE $(date -u +%FT%TZ)"
ls -la $RUN/
