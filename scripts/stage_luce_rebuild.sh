#!/usr/bin/env bash
# jobd CPU job on borg: update lucebox clone to origin/main and rebuild luce_server
# HIP gfx1201+gfx1151 (Dec-7 build was 5e84c5d; sidecar mtp.safetensors auto-discovery
# is in inkling2_backend.cpp). Keep old binary as rollback.
set -uo pipefail
cd /home/caimlas/git/lucebox || { echo NO_REPO; exit 1; }
cp -n server/build-hip/luce_server server/build-hip/luce_server.dec7 2>/dev/null || true
git fetch -q origin main && git checkout -q main && git merge -q --ff-only origin/main || { echo FF_FAIL; exit 1; }
echo "HEAD_NOW $(git rev-parse --short HEAD)"
cmake -S server -B server/build-hip -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DGPU_TARGETS="gfx1201;gfx1151" > /home/caimlas/luce_reconfigure.log 2>&1 || { echo CFG_FAIL; tail -20 /home/caimlas/luce_reconfigure.log; exit 2; }
cmake --build server/build-hip --target luce_server -j 12 > /home/caimlas/luce_rebuild.log 2>&1 || { echo BUILD_FAIL; tail -40 /home/caimlas/luce_rebuild.log; exit 3; }
ls -la server/build-hip/luce_server
server/build-hip/luce_server --help 2>&1 | grep -iE "draft|mtp|spec" | head -6
echo LUCE_BUILD_DONE $(date -u +%FT%TZ)
touch /home/caimlas/luce_build_done.txt
