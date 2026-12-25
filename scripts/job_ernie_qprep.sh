#!/usr/bin/env bash
# jobd iGPU (gfx1151) job on borg — ERNIE quality prep:
# 1. boot vLLM-HTR v0.3.1 head-ON (DSpark-5) on :8095, sample N=30 greedy completions
# 2. swap to head-OFF server, sample same N=30
# 3. byte-equality gate (hy4/NInfer precedent): all 30 must be byte-identical
# 4. LEAVE head-OFF server running (next job runs LCB+tau2 through a tunnel), write marker
set -uo pipefail
RUN=/home/caimlas/ernie-lane/run
M=/home/caimlas/models/ERNIE-5.5-Flash-Preview-HTR
IMAGE=ghcr.io/hawgauto/vllm-htr@sha256:ecb15ba086dcfcf394bc4dccc9174d89b8a7f6af6f212c2d67e0cf6e74b47a08
PORT=8095
PY=/home/caimlas/photon/venv/bin/python
CNAME=ernie55_qlane
RGID=$(getent group render | cut -d: -f3 || echo 993)
mkdir -p $RUN
[ -d $M/draft ] && [ -d $M/flashindexer ] || { echo PACK_MISSING; exit 2; }
sudo -n podman image exists "$IMAGE" || { echo IMAGE_MISSING; exit 4; }
NO_PROXY="127.0.0.1,localhost"; export NO_PROXY no_proxy=127.0.0.1,localhost
stopc() { sudo -n podman rm -f $CNAME >/dev/null 2>&1; sleep 10; }
stopc

# paiton-prod guard: ERNIE HTR needs ~102GB UMA; paiton VLLM engine holds VRAM+RAM (979 lesson)
PAITON_STOPPED=0
stop_paiton() { sudo -n systemctl stop paiton-qwen4.service 2>/dev/null && { PAITON_STOPPED=1; echo PAITON_STOPPED; }; sleep 8; }
start_paiton() { [ "$PAITON_STOPPED" = 1 ] && { sudo -n systemctl start paiton-qwen4.service 2>/dev/null; echo PAITON_RESTARTED; }; }
stop_paiton

# GTT self-heal: post-reboot amdgpu falls back to 62.47GiB ceiling (modprobe conf lost in initramfs). Re-apply live.
if sudo -n cat /sys/module/amdgpu/parameters/no_system_mem_limit 2>/dev/null | grep -q N; then
  echo GTT_HEAL_START
  sudo -n systemctl stop paiton-qwen4.service 2>/dev/null
  sleep 5
  sudo -n rmmod amdgpu amddrm_ttm_helper amdttm 2>&1 | head -2
  sudo -n modprobe amdttm pages_limit=32505856 && sudo -n modprobe amdgpu gttsize=126976 no_system_mem_limit=1 && echo GTT_HEAL_OK
  sleep 4
fi

serve() { # $1 arm
  local arm=$1 SPEC=() CG="[1,2,4,8]"
  # borg host render=993/video=44 collide with GIDs inside vllm-htr image (render=29
  # image-side) -> podman "looking up supplemental groups" crash. Image already ships
  # render(29)+video(27); device access works via --device nodes. Numeric 29/27 only.
  local GRP=(--group-add video --group-add "$RGID")  # RGID=993 host render (658 recipe; 29/27 image-side GIDs = no /dev/kfd access)
  if [ "$arm" = headon ]; then
    SPEC=(--speculative-config "{\"method\":\"dspark\",\"model\":\"/model/draft\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\"}")
    CG="[1,5,6]"
  fi
  for attempt in 1 2 3; do
  sudo -n podman run -d --name $CNAME \
    --memory=117g --memory-swap=117g \
    --security-opt seccomp=unconfined \
    --device=/dev/kfd --device=/dev/dri/renderD129 --ipc=host "${GRP[@]}" \
    -p ${PORT}:8000 \
    -v /home/caimlas/ernie-lane/workspace:/workspace -v $M:/model:ro \
    -e TMPDIR=/tmp \
    -e ERNIE_HTR_MOE_SPAD3=0 -e ERNIE_TABLE_FREE_ROPE=1 \
    -e PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.6 \
    -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
    -e ERNIE_DSPARK_DRAFT_FILTER=1 -e ERNIE_FLASHINDEXER_DECODE=1 \
    "$IMAGE" /model \
    --host 0.0.0.0 --port 8000 --served-model-name ernie-5.5-flash \
    --trust-remote-code --max-model-len 1048576 \
    --kv-cache-dtype nvfp4_ds_mla --kv-cache-memory-bytes 4026531840 \
    --max-num-batched-tokens 2048 --max-num-seqs 1 \
    --reasoning-parser ernie55 \
    --enable-auto-tool-choice --tool-call-parser ernie55 \
    -cc.mode=none -cc.cudagraph_capture_sizes="$CG" \
    "${SPEC[@]}" > $RUN/${arm}_qid.txt 2>&1
  local CID; CID=$(head -c 64 $RUN/${arm}_qid.txt)
  echo "$CID" | grep -qE '^[0-9a-f]{12,64}$' || { echo "CONTAINER_CREATE_FAIL $arm attempt=$attempt: $(head -c 200 $RUN/${arm}_qid.txt)"; stopc; sleep 30; continue; }
  for i in $(seq 1 120); do
    curl -s -m 5 http://127.0.0.1:$PORT/v1/models 2>/dev/null | grep -q ernie && { echo "SERVER_READY $arm polls=$i"; return 0; }
    sudo -n podman ps -a --format "{{.Status}}" --filter name=$CNAME | grep -qiE "exited|dead" && { echo "CONTAINER_DIED $arm attempt=$attempt"; sudo -n podman logs $CNAME > $RUN/${arm}_boot.log 2>&1; tail -30 $RUN/${arm}_boot.log; stopc; sleep 30; continue; }
    echo "BOOT_WAIT $arm poll=$i $(date -u +%T)"; sleep 30
  done
  echo "BOOT_TIMEOUT $arm"; sudo -n podman logs $CNAME > $RUN/${arm}_boot.log 2>&1; tail -30 $RUN/${arm}_boot.log; stopc; sleep 30
  done
  return 1
}

sample30() { # $1 arm — N=30 identical greedy prompts, save raw text
  $PY - "$1" "$RUN/bytegate_$1.json" <<'EOF'
import json, sys, urllib.request as ur, time
arm, outp = sys.argv[1], sys.argv[2]
BASE = "http://127.0.0.1:8095/v1/chat/completions"
prompts = []
seed_prompts = [
 "Write a Python function that returns the nth Fibonacci number.",
 "Explain briefly: what is a hash table collision?",
 "Write a regex matching a YYYY-MM-DD date.",
 "What is 17 * 23? Answer with the number only.",
 "Summarize the plot of a heist movie in two sentences.",
 "Write a bash one-liner to count lines in all .py files.",
 "Convert 1010 binary to decimal.",
 "Give three reasons cities have heat islands.",
 "Write a SQL query joining users and orders for orders above 100.",
 "Fix: for i in range(10) print(i)   (python syntax)",
]
for k in range(3):
    for p in seed_prompts:
        prompts.append(f"{p} (variant {k})")
res = []
for i, p in enumerate(prompts):
    body = json.dumps({"model":"ernie-5.5-flash","messages":[{"role":"user","content":p}],
                       "max_tokens":64,"temperature":0,"top_k":1}).encode()
    for attempt in range(3):
        try:
            d = json.loads(ur.urlopen(ur.Request(BASE, body, {"Content-Type":"application/json"}), timeout=600).read())
            txt = d["choices"][0]["message"]["content"]
            res.append({"i": i, "prompt": p, "content": txt, "reasoning": (d["choices"][0]["message"].get("reasoning_content") or "")})
            break
        except Exception as e:
            print("retry", i, e, flush=True); time.sleep(20)
    else:
        res.append({"i": i, "prompt": p, "content": None, "error": "3x fail"})
    print(f"sample {i+1}/30 arm={arm}", flush=True)
json.dump({"arm":arm,"samples":res}, open(outp,"w"))
print("SAMPLES_DONE", arm, "empties:", sum(1 for r in res if not r["content"]))
EOF
}

echo "=== ARM head-ON $(date -u +%FT%TZ)"
serve headon || { echo "HEADON_BOOT_FAIL"; exit 5; }
sudo -n podman logs $CNAME > $RUN/qserver_headon.log 2>&1
grep -aiE "accept|spec_decode|draft" $RUN/qserver_headon.log | tail -8 > $RUN/accept_headon_quality.log || true
sample30 headon || { echo "HEADON_SAMPLE_FAIL"; stopc; exit 6; }
stopc

echo "=== ARM head-OFF $(date -u +%FT%TZ)"
serve headoff || { echo "HEADOFF_BOOT_FAIL"; exit 5; }
sudo -n podman logs $CNAME > $RUN/qserver_headoff.log 2>&1
sample30 headoff || { echo "HEADOFF_SAMPLE_FAIL"; stopc; exit 6; }

$PY - <<'EOF'
import json
a = json.load(open("/home/caimlas/ernie-lane/run/bytegate_headon.json"))["samples"]
b = json.load(open("/home/caimlas/ernie-lane/run/bytegate_headoff.json"))["samples"]
diff = [x["i"] for x, y in zip(a, b) if (x.get("content"), x.get("reasoning")) != (y.get("content"), y.get("reasoning"))]
n = len(a)
print(f"BYTEEQUAL {n-len(diff)}/{n} exact; mismatch indices: {diff[:10]}")
json.dump({"n": n, "equal": n-len(diff), "mismatch_idx": diff},
          open("/home/caimlas/ernie-lane/run/bytegate_result.json","w"))
EOF

# leave head-OFF container running for the quality job; marker for next leg
rm -f /home/caimlas/ernie_qlane_ready.txt
sudo -n podman ps --format "{{.Names}} {{.Status}}" --filter name=$CNAME | grep -q "$CNAME" && touch /home/caimlas/ernie_qlane_ready.txt
echo "QLANE_UP=$(ls /home/caimlas/ernie_qlane_ready.txt 2>/dev/null | wc -l)"
echo ERNIE_QPREP_DONE $(date -u +%FT%TZ)
start_paiton
