#!/usr/bin/env bash
# No-GPU staging on borg: clone llama.cpp at PR #35154 head (SWA-KV branch) and
# build HIP gfx1201 + Vulkan-capable? HIP only (R9700). CPU job on borg.
set -uo pipefail
SRC=/home/caimlas/git/glimmer-swa-src
SHA=e09483ccbf39153b8b8825586cb5d0bf7006d7dc   # PR #35154 head (branch swa-kv-cache-types, ruanslv/llama.cpp)
BUILD=/home/caimlas/builds/glimmer-swa-hip
mkdir -p /home/caimlas/git /home/caimlas/builds
if [ ! -d "$SRC/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$SRC" || { echo CLONE_FAIL; exit 1; }
fi
cd "$SRC"
git fetch -q https://github.com/ruanslv/llama.cpp pull/35154/head || { echo FETCH_FAIL; exit 1; }
git checkout -q "$SHA" || git checkout -q FETCH_HEAD || { echo CHECKOUT_FAIL; exit 1; }
echo "HEAD_NOW $(git rev-parse HEAD)"
grep -rn "cache-type-k-swa" tools/server/ llama/ ggml/ include 2>/dev/null | head -3
# dflash presence (PR 35153 merged master ancestor?)
grep -rn "draft-dflash2" common/ tools/ 2>/dev/null | head -2
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1201 -DCMAKE_CXX_FLAGS="-O2" \
  -DLLAMA_CURL=OFF -DGGML_HIP_NO_HIPBLASLT=OFF >/home/caimlas/builds/glimmer-swa-configure.log 2>&1 || \
  { echo CONFIGURE_FAIL; tail -30 /home/caimlas/builds/glimmer-swa-configure.log; exit 2; }
cmake --build "$BUILD" --config Release -j 12 --target llama-server llama-bench >/home/caimlas/builds/glimmer-swa-build.log 2>&1 || \
  { echo BUILD_FAIL; tail -40 /home/caimlas/builds/glimmer-swa-build.log; exit 3; }
ls -la "$BUILD/bin/llama-server" "$BUILD/bin/llama-bench" 2>/dev/null
echo GLIMMER_SWA_BUILD_DONE $(date -u +%FT%TZ)
touch /home/caimlas/glimmer_swa_build_done.txt
