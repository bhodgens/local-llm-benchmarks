#!/bin/bash
# R9700 Bonsai-2.5 depth window: bare vs DFlash2 n7 vs n4 at 33K, identical flags.
# Stops flashnext only, restores + verifies at the end. Idempotent-ish: logs everything.
set -u
LOG=/root/bench_bonsai9700/win3.log
: > "$LOG"
log(){ echo "[$(date -u +%H:%M:%S)] $*" >> "$LOG"; }
SERV=/root/prism-llama-b12232/llama-server
MODEL=/root/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
DRAFT=/root/bench25/bonsai25-adapted-Q4K-Q6K.gguf
health(){ curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$1/health"; }
avail_gb(){ awk '/^MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo; }

log "START win3  avail=$(avail_gb)G"
log "pre: flashnext=$(systemctl is-active flashnext) bonsai=$(systemctl is-active bonsai25-ptq1-borg)"

systemctl stop flashnext
for i in $(seq 1 45); do sleep 2; [ "$(systemctl is-active flashnext)" = "inactive" ] && break; done
log "flashnext=$(systemctl is-active flashnext) avail=$(avail_gb)G"

if command -v lsof >/dev/null 2>&1; then
  if [ -e /dev/shm/strata-arena ] && ! lsof /dev/shm/strata-arena >/dev/null 2>&1; then
    rm -f /dev/shm/strata-arena && log "removed orphan /dev/shm/strata-arena"
  fi
fi
rocm-smi --showmeminfo vram 2>/dev/null | grep -iE "used|total" | head -4 >> "$LOG"

run_cfg(){
  name=$1; shift
  if [ "$(avail_gb)" -lt 20 ]; then log "ABORT $name: avail=$(avail_gb)G"; return 1; fi
  log "CFG $name start avail=$(avail_gb)G"
  HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/root/prism-llama-b12232 GGML_CUDA_NO_PEER_COPY=ON \
    "$SERV" -m "$MODEL" -fa on -ngl 999 -c 65536 -np 1 --jinja \
    --reasoning off --reasoning-format deepseek --no-webui --metrics \
    --host 127.0.0.1 --port 8496 "$@" > "/root/bench_bonsai9700/srv_$name.log" 2>&1 &
  SPID=$!
  ok=""
  for i in $(seq 1 60); do sleep 2; [ "$(health 8496)" = "200" ] && { ok=1; break; }; done
  log "CFG $name health=$(health 8496) pid=$SPID up=${ok:-no}"
  if [ -z "$ok" ]; then tail -5 "/root/bench_bonsai9700/srv_$name.log" >> "$LOG"; fi
  if [ -n "$ok" ]; then
    python3 /tmp/probe_depth_bare.py http://127.0.0.1:8496 "$name" 33000 \
      > "/root/bench_bonsai9700/probe_$name.json" 2> "/root/bench_bonsai9700/probe_$name.err"
    log "CFG $name probe rc=$? $(tr -d '\n' < /root/bench_bonsai9700/probe_$name.json | tail -c 400)"
  fi
  kill "$SPID" 2>/dev/null; sleep 4; kill -9 "$SPID" 2>/dev/null; sleep 2
  log "CFG $name stopped avail=$(avail_gb)G"
}

run_cfg bare
run_cfg n7 -md "$DRAFT" -ngld 999 --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-p-min 0
run_cfg n4 -md "$DRAFT" -ngld 999 --spec-type draft-dflash --spec-draft-n-max 4 --spec-draft-p-min 0

log "RESTORE flashnext"
systemctl start flashnext
for i in $(seq 1 60); do sleep 5; [ "$(health 8080)" = "200" ] && break; done
log "flashnext=$(systemctl is-active flashnext) health8080=$(health 8080)"
curl -s --max-time 300 http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"flashnext","messages":[{"role":"user","content":"What is 17 times 23? Answer with the number only."}],"max_tokens":64,"temperature":0}' \
  | head -c 600 >> "$LOG"
echo >> "$LOG"
log "8453 health=$(health 8453)"
log "DONE"
