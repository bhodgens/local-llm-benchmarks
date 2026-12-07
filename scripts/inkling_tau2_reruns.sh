#!/bin/bash
# Sequential tau2 re-runs for both Lucebox lanes with the verified sim shape.
set -x
BENCH=/home/caimlas/bench-venv/bin/python
LANE=/home/caimlas/llm-benchmarks/scripts/lane_inkling_lucebox_borg.py
LOGS=/home/caimlas/luceloop_lane2.log
LOGI=/home/caimlas/inkling_lucebox_lane.log

# wait for sim health
for i in $(seq 1 30); do
  curl -s --max-time 3 http://127.0.0.1:18095/health | grep -q ok && break
  sleep 10
done

# LuceLoop server is up on 18098 - rerun its tau2 leg
LANE_NAME=luceloop-26b-fast-iq4nl-lucebox LANE_DISPLAY="LuceLoop-26B-Fast IQ4_NL (R9700 Lucebox) rerun" \
  $BENCH $LANE tau2 >> $LOGS 2>&1
echo "LCELOOP-TAU2-RERUN-DONE" >> $LOGS

# swap server to base Inkling
ssh borg 'pkill -f "build-hip/luce_serv[e]r" ; sleep 5; setsid sh -c "nohup /home/caimlas/git/lucebox/server/build-hip/luce_server /home/caimlas/models/Inkling-2-Mini-IQ4_NL.gguf --profile inkling2-r9700 --port 8090 --host 0.0.0.0 > /home/caimlas/luce_inkling3.log 2>&1 < /dev/null &"; true'
for i in $(seq 1 40); do
  curl -s --max-time 3 http://127.0.0.1:18098/health | grep -q ok && break
  sleep 10
done
LANE_NAME=inkling-2-mini-iq4nl-lucebox LANE_DISPLAY="Inkling-2-Mini IQ4_NL (R9700 Lucebox) rerun" \
  $BENCH $LANE tau2 >> $LOGI 2>&1
echo "INKLING-TAU2-RERUN-DONE" >> $LOGI
echo ALL-RERUNS-FINISHED
