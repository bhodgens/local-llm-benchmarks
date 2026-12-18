#!/usr/bin/env bash
# jobd wrapper (execs ON borg, card1 iGPU): Inkling-2-Mini gfx1151.
# B1: llama.cpp-HIP pinned via HIP_VISIBLE_DEVICES=1 only (571 died from the
#     ROCR double-filter -> "no ROCm-capable device").
# B2: nefon EXL3 (build-hip1151) with turboderp/Inkling-2-Mini-exl3 rev sc_4.10bpw (~14GB).
set -uo pipefail
cd /home/caimlas
RUN=/home/caimlas/inkling_remeasure_20261217
GGUF=/home/caimlas/models/Inkling-2-Mini-IQ4_NL.gguf
BENCHDIR=/home/caimlas/lcpp-build
PY=/home/caimlas/photon/venv/bin/python
[ -x "$PY" ] || PY=python3

echo "=== PREFLIGHT $(date -u +%FT%TZ) host=$(hostname -s)"
rocm-smi --showmeminfo vram | grep -E "GPU\[" | tee $RUN/preflight_vram_b.txt
free -g | head -2 | tee $RUN/preflight_mem_b.txt
{ echo -n "amdgpu.gtt_size="; cat /sys/module/amdgpu/parameters/gtt_size 2>/dev/null || echo NA;
  echo -n "aperture="; dmesg 2>/dev/null | grep -oE "aperture size[^\"]*" | head -1 || echo NA;
  grep -iE "DirectMap4k|DirectMap2M|DirectMap1G" /proc/meminfo; } | tee $RUN/preflight_gtt.txt
pgrep -f "luce_serv[e]r|build-gohip/bin/llama-cl[i]|llama-serv[e]r|nefon-serv[e]" && { echo FOREIGN; exit 3; }

cleanup() {
  [ -n "${L1:-}" ] && kill $L1 2>/dev/null
  [ -n "${NF:-}" ] && kill $NF 2>/dev/null
  pkill -f "lcpp-build/bin/llama-serv[e]r" 2>/dev/null
  pkill -f "build-hip1151/nefon-serv[e]" 2>/dev/null
  sleep 3; echo CLEANUP_DONE
}
trap cleanup EXIT

echo "=== LEG B1: llama.cpp-HIP on gfx1151 (HIP_VISIBLE_DEVICES=1)"
B1_OK=0
HIP_VISIBLE_DEVICES=1 $BENCHDIR/bin/llama-bench -m $GGUF -ngl 99 -fa 1 -p 512 -n 128 -r 2 -o json > $RUN/igpu_llama_bench_pp512.json 2> $RUN/igpu_llama_bench.err
if grep -q "avg_ts" $RUN/igpu_llama_bench_pp512.json 2>/dev/null; then
  B1_OK=1
  HIP_VISIBLE_DEVICES=1 $BENCHDIR/bin/llama-bench -m $GGUF -ngl 99 -fa 1 -p 16384 -n 128 -r 1 -o json > $RUN/igpu_llama_bench_pp16k.json 2>> $RUN/igpu_llama_bench.err
  HIP_VISIBLE_DEVICES=1 $BENCHDIR/bin/llama-server -m $GGUF --port 8092 --host 127.0.0.1 -ngl 99 -fa on -c 20480 > $RUN/igpu_llahip_server.log 2>&1 &
  L1=$!
  R=0; for i in $(seq 1 200); do curl -s -m 3 http://127.0.0.1:8092/health 2>/dev/null | grep -q '"ok"' && { R=1; break; }; sleep 3; done
  echo "B1_SERVER_UP=$R"
  [ $R -eq 1 ] && $PY /home/caimlas/inkling_borg_probe.py 8092 igpu_llahip $RUN/igpu_llahip_probe.json
  kill $L1 2>/dev/null; wait $L1 2>/dev/null; L1=""; sleep 5
else
  echo "B1_FAILED:"; tail -8 $RUN/igpu_llama_bench.err
fi

echo "=== LEG B2: nefon EXL3 gfx1151"
NFDIR=/home/caimlas/models/Inkling-2-Mini-exl3-sc410
if [ ! -f "$NFDIR/config.json" ]; then
  echo "downloading turboderp/Inkling-2-Mini-exl3@sc_4.10bpw (~14GB)..."
  /home/caimlas/photon/venv/bin/hf download turboderp/Inkling-2-Mini-exl3 \
    --revision sc_4.10bpw --local-dir $NFDIR > $RUN/nefon_dl2.log 2>&1
  echo "DL_RC=$?"; tail -2 $RUN/nefon_dl2.log; du -sh $NFDIR 2>/dev/null
fi
if [ -f "$NFDIR/config.json" ]; then
  HIP_VISIBLE_DEVICES=1 /home/caimlas/photon/nefon/nefon/build-hip1151/nefon-serve --model "$NFDIR" \
    --host 127.0.0.1 --port 8093 --max-context 65536 > $RUN/nefon_server.log 2>&1 &
  NF=$!
  R=0; for i in $(seq 1 400); do curl -s -m 3 http://127.0.0.1:8093/health >/dev/null 2>&1 && { R=1; break; }; sleep 3; done
  echo "NEFON_UP=$R after ${i} polls"
  if [ $R -eq 1 ]; then
    $PY /home/caimlas/inkling_borg_probe.py 8093 igpu_nefon $RUN/igpu_nefon_probe.json
    grep -iE "accept|draft|spec" $RUN/nefon_server.log | tail -6 > $RUN/nefon_accept.txt
  else
    echo NEFON_NOT_UP; tail -25 $RUN/nefon_server.log
  fi
  kill $NF 2>/dev/null; wait $NF 2>/dev/null; NF=""
fi
echo "JOB_B2_DONE $(date -u +%FT%TZ) B1_OK=$B1_OK"
