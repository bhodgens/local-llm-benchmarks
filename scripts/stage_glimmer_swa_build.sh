#!/usr/bin/env bash
# jobd CPU job on borg: clone llama.cpp at PR #35154 head + build HIP gfx1201 (R9700).
# v2: retries on the clone/fetch (852 died on connection reset), partial clone.
set -uo pipefail
SRC=/home/caimlas/git/glimmer-swa-src
SHA=e09483ccbf39153b8b8825586cb5d0bf7006d7dc   # PR #35154 head (ruanslv:swa-kv-cache-types)
BUILD=/home/caimlas/builds/glimmer-swa-hip
mkdir -p /home/caimlas/git /home/caimlas/builds
if [ ! -d "$SRC/.git" ]; then
  rm -rf "$SRC"
  for i in 1 2 3; do
    git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$SRC" && break
    echo "clone retry $i"; rm -rf "$SRC"; sleep 20
  done
  [ -d "$SRC/.git" ] || { echo CLONE_FAIL; exit 1; }
fi
cd "$SRC"
for i in 1 2 3; do
  git fetch -q origin pull/35154/head && break
  echo "fetch retry $i"; sleep 20
done
git cat-file -e "$SHA" 2>/dev/null || git fetch -q https://github.com/ruanslv/llama.cpp "$SHA" || git fetch -q origin pull/35154/head
git checkout -q "$SHA" 2>/dev/null || git checkout -q FETCH_HEAD || { echo CHECKOUT_FAIL; exit 1; }
echo "HEAD_NOW $(git rev-parse HEAD)"
git rev-parse HEAD | grep -q "^$SHA" || echo "SHA_NOTE got=$(git rev-parse HEAD)"
grep -rn "cache-type-k-swa" tools/ common/ ggml/ include/ 2>/dev/null | head -3
export CMAKE_PREFIX_PATH=/opt/rocm
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DLLAMA_CURL=OFF > /home/caimlas/builds/glimmer-swa-configure.log 2>&1 || \
  { echo CONFIGURE_FAIL; tail -25 /home/caimlas/builds/glimmer-swa-configure.log; exit 2; }
cmake --build "$BUILD" -j 12 --target llama-server llama-bench > /home/caimlas/builds/glimmer-swa-build.log 2>&1 || \
  { echo BUILD_FAIL; tail -40 /home/caimlas/builds/glimmer-swa-build.log; exit 3; }
ls -la "$BUILD/bin/llama-server" "$BUILD/bin/llama-bench" 2>/dev/null || ls -la "$BUILD/tools/server/" | grep llama- 
"$BUILD/bin/llama-server" --help 2>/dev/null | grep -c cache-type-k-swa
echo GLIMMER_SWA_BUILD_DONE $(date -u +%FT%TZ)
touch /home/caimlas/glimmer_swa_build_done.txt
