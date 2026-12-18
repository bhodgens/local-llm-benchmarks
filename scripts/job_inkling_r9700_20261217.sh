#!/usr/bin/env bash
# jobd wrapper (execs ON borg): Inkling-2-Mini R9700 speed — Lucebox HIP + llama.cpp-HIP
set -uo pipefail
cd /home/caimlas
RUN=/home/caimlas/inkling_remeasure_20261217
mkdir -p $RUN
GGUF=/home/caimlas/models/Inkling-2-Mini-IQ4_NL.gguf
LUCE=/home/caimlas/git/lucebox/server/build-hip/luce_server
BENCHDIR=/home/caimlas/lcpp-build
ROCM=/opt/rocm-7.2.4
PY=/home/caimlas/photon/venv/bin/python
[ -x "$PY" ] || PY=python3

echo "=== PREFLIGHT $(date -u +%FT%TZ) host=$(hostname -s)"
export HIP_VISIBLE_DEVICES=0
rocm-smi --showmeminfo vram | grep -E "GPU\[" | tee $RUN/preflight_vram.txt
rocm-smi --showuse | grep -E "GPU\[" | tee -a $RUN/preflight_vram.txt
rocm-smi --showclocks 2>/dev/null | grep -E "sclk|mclk|fclk" | head -8 > $RUN/preflight_clocks.txt
ps -eo user,pid,cmd | grep -E "luce_serv|llama-serv|nefon-serv|vllm|llama-cl[i]" | grep -v grep | tee $RUN/preflight_procs.txt
pgrep -f "build-gohip/bin/llama-cl[i]" && { echo "FOREIGN_GPU_PROC_RUNNING - aborting"; exit 3; }
echo "SIDEcars:"; ls -la /home/caimlas/models/mtp.safetensors; sha256sum /home/caimlas/models/mtp.safetensors | tee $RUN/sidecar_sha.txt

cleanup() {
  [ -n "${LCB_PID:-}" ] && kill $LCB_PID 2>/dev/null
  [ -n "${LCP_PID:-}" ] && kill $LCP_PID 2>/dev/null
  pkill -f "build-hip/luce_serv[e]r" 2>/dev/null
  pkill -f "lcpp-build/bin/llama-serv[e]r" 2>/dev/null
  sleep 3; echo "CLEANUP_DONE"
}
trap cleanup EXIT

echo "=== LEG A1: Lucebox native HIP server (profile inkling2-r9700, DSpark auto sidecar)"
$LUCE $GGUF --profile inkling2-r9700 --port 8090 --host 127.0.0.1 > $RUN/luce_server.log 2>&1 &
LCB_PID=$!
for i in $(seq 1 200); do curl -s -m 3 http://127.0.0.1:8090/health >/dev/null 2>&1 && break; sleep 3; done
if ! curl -s -m 3 http://127.0.0.1:8090/health >/dev/null 2>&1; then
  echo "LUCE_SERVER_NOT_UP"; tail -20 $RUN/luce_server.log; exit 4
fi
grep -E "DSpark|draft|spec" $RUN/luce_server.log | head -8 | tee $RUN/luce_dspark_lines.txt
$PY /home/caimlas/inkling_borg_probe.py 8090 lucebox $RUN/luce_probe.json | tee $RUN/luce_probe_stdout.txt
grep -iE "accept|spec" $RUN/luce_server.log | tail -10 > $RUN/luce_accept_tail.txt || true
kill $LCB_PID 2>/dev/null; wait $LCB_PID 2>/dev/null; LCB_PID=""
sleep 5
cp $RUN/luce_server.log /home/caimlas/luce_inkling_re_20261217.log

echo "=== LEG A2: llama.cpp-HIP (stock master 918fe468d build)"
if [ ! -x $BENCHDIR/bin/llama-bench ]; then echo "LLAMA_BUILD_MISSING"; exit 5; fi
ROCR_VISIBLE_DEVICES=0 $BENCHDIR/bin/llama-bench -m $GGUF -ngl 99 -fa 1 -p 512 -n 128 -r 2 -o json > $RUN/llama_bench_pp512.json 2> $RUN/llama_bench_pp512.err
echo "PP512_RESULT: $(tr -d ' \n' < $RUN/llama_bench_pp512.json | head -c 400)"
ROCR_VISIBLE_DEVICES=0 $BENCHDIR/bin/llama-bench -m $GGUF -ngl 99 -fa 1 -p 16384 -n 128 -r 1 -o json > $RUN/llama_bench_pp16k.json 2>> $RUN/llama_bench_pp512.err
echo "PP16K_RESULT: $(tr -d ' \n' < $RUN/llama_bench_pp16k.json | head -c 400)"
# decode at depth: server with 16K ctx, warm prompt, measure tg
$BENCHDIR/bin/llama-server -m $GGUF --port 8091 --host 127.0.0.1 -ngl 99 -fa on -c 20480 > $RUN/llahip_server.log 2>&1 &
LCP_PID=$!
for i in $(seq 1 200); do curl -s -m 3 http://127.0.0.1:8091/health >/dev/null 2>&1 && break; sleep 3; done
$PY /home/caimlas/inkling_borg_probe.py 8091 llahip $RUN/llahip_probe.json | tee $RUN/llahip_probe_stdout.txt
kill $LCP_PID 2>/dev/null; wait $LCP_PID 2>/dev/null; LCP_PID=""

echo "=== ENGINE VERSIONS"
$LUCE --version 2>/dev/null | head -2 | tee $RUN/luce_version.txt
$BENCHDIR/bin/llama-bench --version 2>/dev/null | head -1 | tee $RUN/llahip_version.txt
echo "JOB_A_DONE $(date -u +%FT%TZ)"
