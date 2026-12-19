#!/usr/bin/env bash
# jobd CPU job on borg: build llama.cpp for gfx1151 HIP for the Glimmer iGPU lane.
# Two builds: (A) master e922afc6ea (PR #35153 DFlash-2 native), (B) PR #35154 head
# e09483cc (SWA-KV) IF buildable on gfx1151 too (bonus arm per parent steer).
set -uo pipefail
MASTER=e922afc6ea
SRC1=/home/caimlas/git/glimmer-strix-src
B1=/home/caimlas/builds/glimmer-strix-hip
mkdir -p /home/caimlas/git /home/caimlas/builds
[ -d "$SRC1/.git" ] || git clone -q https://github.com/ggml-org/llama.cpp "$SRC1"
cd "$SRC1"
git fetch -q origin "$MASTER" 2>/dev/null || git fetch -q origin
git checkout -q "$MASTER" 2>/dev/null || { echo CHECKOUT_MASTER_FAIL; exit 1; }
echo "HEAD1 $(git rev-parse HEAD)"
grep -rn "draft-dflash2" common/ tools/ 2>/dev/null | head -2
cmake -S . -B "$B1" -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 \
  -DLLAMA_CURL=OFF -DGGML_HIP_NO_HIPBLASLT=OFF > /home/caimlas/builds/glimmer-strix-cfg.log 2>&1 || { echo CFG_FAIL; tail -20 /home/caimlas/builds/glimmer-strix-cfg.log; exit 2; }
cmake --build "$B1" -j 12 --target llama-server llama-bench > /home/caimlas/builds/glimmer-strix-build.log 2>&1 || { echo BUILD_FAIL; tail -30 /home/caimlas/builds/glimmer-strix-build.log; exit 3; }
ls -la "$B1/bin/llama-server" "$B1/bin/llama-bench" 2>/dev/null || ls -la "$B1/tools/server/llama-server" 2>/dev/null
echo STRIX_BUILD_DONE $(date -u +%FT%TZ)
touch /home/caimlas/glimmer_strix_build_done.txt
