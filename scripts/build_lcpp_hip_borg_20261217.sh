#!/usr/bin/env bash
# jobd cpu job on borg: extract staged llama.cpp-master (918fe468d, inkling2_loop +
# HIP FA indexed-bias #33063 in-tree) and build HIP for gfx1201;gfx1151.
set -uo pipefail
cd /home/caimlas
echo "BUILD_START $(date -u +%FT%TZ)"
rm -rf /home/caimlas/lcpp-src
tar xzf /home/caimlas/lcpp-master-918fe468d.tar.gz
mv /home/caimlas/llama.cpp-master /home/caimlas/lcpp-src
cd /home/caimlas/lcpp-src
git init -q . 2>/dev/null || true
cmake -B /home/caimlas/lcpp-build -DGGML_HIP=ON -DGPU_TARGETS="gfx1201;gfx1151" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_COMPILER=/opt/rocm-7.2.4/lib/llvm/bin/clang++ \
  -DLLAMA_CURL=OFF > /home/caimlas/lcpp_configure.log 2>&1
RC=$?
echo "CONFIGURE_RC=$RC"; tail -3 /home/caimlas/lcpp_configure.log
[ $RC -ne 0 ] && { tail -30 /home/caimlas/lcpp_configure.log; exit 1; }
cmake --build /home/caimlas/lcpp-build --target llama-server llama-bench -j 12 > /home/caimlas/lcpp_build.log 2>&1
RC=$?
echo "BUILD_RC=$RC"; tail -5 /home/caimlas/lcpp_build.log
ls -la /home/caimlas/lcpp-build/bin/llama-bench /home/caimlas/lcpp-build/bin/llama-server 2>/dev/null
/home/caimlas/lcpp-build/bin/llama-bench --version 2>&1 | head -2
echo "BUILD_DONE $(date -u +%FT%TZ)"
[ $RC -eq 0 ]
