#!/usr/bin/env bash
# jobd wrapper (execs ON borg): Inkling-2-Mini on Strix iGPU (gfx1151), UMA.
# Leg B1: llama.cpp-HIP (fresh stock build, gfx1151 in targets). Leg B2 (only if B1 fails): nefon EXL3.
set -uo pipefail
cd /home/caimlas
RUN=/home/caimlas/inkling_remeasure_20261217
mkdir -p $RUN
GGUF=/home/caimlas/models/Inkling-2-Mini-IQ4_NL.gguf
BENCHDIR=/home/caimlas/lcpp-build
PY=/home/caimlas/photon/venv/bin/python
[ -x "$PY" ] || PY=python3

echo "=== PREFLIGHT $(date -u +%FT%TZ) host=$(hostname -s)"
rocm-smi --showmeminfo vram | grep -E "GPU\[" | tee $RUN/preflight_vram_b.txt
free -g | head -2 | tee $RUN/preflight_mem_b.txt
echo "== GTT/aperture params:" | tee $RUN/preflight_gtt.txt
for p in gtt_size gtt_size_mb vm_size; do cat /sys/module/amdgpu/parameters/$p 2>/dev/null | xargs -I{} echo "amdgpu.$p={}" ; done >> $RUN/preflight_gtt.txt
cat /proc/meminfo | grep -iE "DirectMap|Shmem" | head -3 >> $RUN/preflight_gtt.txt
rocm-smi --showclocks 2>/dev/null | grep -E "sclk|mclk|fclk" | head -8 > $RUN/preflight_clocks_b.txt
pgrep -f "luce_serv[e]r|build-gohip/bin/llama-cl[i]|llama-serv[e]r" && { echo "FOREIGN_GPU_PROC - abort"; exit 3; }

cleanup() {
  [ -n "${LCP_PID:-}" ] && kill $LCP_PID 2>/dev/null
  [ -n "${NF_PID:-}" ] && kill $NF_PID 2>/dev/null
  pkill -f "lcpp-build/bin/llama-serv[e]r" 2>/dev/null
  pkill -f "build-hip1151/nefon-serv[e]" 2>/dev/null
  sleep 3; echo "CLEANUP_DONE"
}
trap cleanup EXIT

echo "=== LEG B1: llama.cpp-HIP on gfx1151 (ROCR_VISIBLE_DEVICES=1)"
B1_OK=0
HIP_VISIBLE_DEVICES=1 ROCR_VISIBLE_DEVICES=1 $BENCHDIR/bin/llama-bench -m $GGUF -ngl 99 -fa 1 -p 512 -n 128 -r 2 -o json > $RUN/igpu_llama_bench_pp512.json 2> $RUN/igpu_llama_bench.err
if grep -q "pp512_t" $RUN/igpu_llama_bench_pp512.json 2>/dev/null; then
  B1_OK=1
  echo "PP512_IGPU: $(tr -d ' \n' < $RUN/igpu_llama_bench_pp512.json | head -c 400)"
  HIP_VISIBLE_DEVICES=1 ROCR_VISIBLE_DEVICES=1 $BENCHDIR/bin/llama-bench -m $GGUF -ngl 99 -fa 1 -p 16384 -n 128 -r 1 -o json > $RUN/igpu_llama_bench_pp16k.json 2>> $RUN/igpu_llama_bench.err
  echo "PP16K_IGPU: $(tr -d ' \n' < $RUN/igpu_llama_bench_pp16k.json | head -c 400)"
  HIP_VISIBLE_DEVICES=1 ROCR_VISIBLE_DEVICES=1 $BENCHDIR/bin/llama-server -m $GGUF --port 8092 --host 127.0.0.1 -ngl 99 -fa on -c 20480 > $RUN/igpu_llahip_server.log 2>&1 &
  LCP_PID=$!
  for i in $(seq 1 200); do curl -s -m 3 http://127.0.0.1:8092/health >/dev/null 2>&1 && break; sleep 3; done
  if curl -s -m 3 http://127.0.0.1:8092/health >/dev/null 2>&1; then
    $PY /home/caimlas/inkling_borg_probe.py 8092 igpu_llahip $RUN/igpu_llahip_probe.json
  else
    echo "IGPU_SERVER_NOT_UP"; tail -15 $RUN/igpu_llahip_server.log
  fi
  kill $LCP_PID 2>/dev/null; wait $LCP_PID 2>/dev/null; LCP_PID=""
else
  echo "B1_FAILED — falling through to nefon"; tail -20 $RUN/igpu_llama_bench.err
fi

echo "=== LEG B2: nefon EXL3 (gfx1151 build) — only if B1 failed"
if [ $B1_OK -eq 0 ] && [ -x /home/caimlas/photon/nefon/nefon/build-hip1151/nefon-serve ]; then
  NFDIR=/home/caimlas/models/Inkling-2-Mini-exl3
  if [ ! -d "$NFDIR" ]; then
    echo "downloading turboderp/Inkling-2-Mini-exl3 sc_2.10bpw..."
    /home/caimlas/photon/venv/bin/hf download turboderp/Inkling-2-Mini-exl3 \
      --include "*sc_2.10bpw*" --local-dir $NFDIR > $RUN/nefon_dl.log 2>&1 || { echo "DL_FAIL"; tail -5 $RUN/nefon_dl.log; }
  fi
  if [ -d "$NFDIR" ]; then
    /home/caimlas/photon/nefon/nefon/build-hip1151/nefon-serve --model "$NFDIR" --host 127.0.0.1 --port 8093 \
      --max-context 131072 > $RUN/nefon_server.log 2>&1 &
    NF_PID=$!
    for i in $(seq 1 300); do curl -s -m 3 http://127.0.0.1:8093/health >/dev/null 2>&1 && break; sleep 3; done
    if curl -s -m 3 http://127.0.0.1:8093/health >/dev/null 2>&1; then
      $PY /home/caimlas/inkling_borg_probe.py 8093 igpu_nefon $RUN/igpu_nefon_probe.json
    else
      echo "NEFON_SERVER_NOT_UP"; tail -20 $RUN/nefon_server.log
    fi
    kill $NF_PID 2>/dev/null; wait $NF_PID 2>/dev/null; NF_PID=""
  fi
fi

echo "VERSION: $($BENCHDIR/bin/llama-bench --version 2>/dev/null | head -1)"
echo "JOB_B_DONE $(date -u +%FT%TZ)"
