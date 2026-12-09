#!/usr/bin/env bash
# ws64 build wrapper (name is the pgrep handle; do not rename)
cd ~/git/ws64-eval
nice -n 10 cmake --build build -j 10 --target llama-server test-looped-mtp >> build.log 2>&1
echo "$(date '+%F %T') BUILD_EXIT rc=$?" >> build.log
