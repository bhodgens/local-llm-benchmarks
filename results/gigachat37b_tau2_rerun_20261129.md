# GigaChat4-37B-A4B — tau2 clean rerun, 2026-11-29

## Purpose
Remove the CPU user-sim timeout confound from the intake lane's tau2 row
(0.133, 2/15, 12/15 timeouts — sim was CPU-mode because the 3060 was held by TTS).

## Deviation
User-sim (LFM2.5-8B-A1B-Clean-RealWorld-v2 Q4_K_M) placed on the V100 GPU
instead of the 3060: 3060 had ~3.3 GiB free beside TTS (:8001, 6.9 GiB) <
5.15 GiB sim weights; the on-3060 load attempt OOMed (sim3060_attempt.log).
V100 carried agent (23.3 GiB + KV) + sim (5.7 GiB) co-resident during the
prod window — 4.91 GiB VRAM free after both loads. This is GPU-mode sim,
matching the canonical protocol used for the Bonsai-2.5 0.4667 row.

## Config (single variable vs intake = sim placement)
- Agent: llama.cpp-pr32767 build-gigachat4 (b12430), GigaChat4-37B-A4B Q4_K_M
  (`/home/files/llms/gigachat4-37b/`, sha 336fd6c4e50494aa...), :18097,
  `-ngl 99 -c 65536 -fa on --jinja --reasoning-format deepseek -ctk/-ctv q8_0
  -np 1 -sm layer --spec-type draft-mtp --spec-draft-n-max 3 --metrics`
- Sim: /var/tmp/llms/ling32/llama-src/build-v100, :18099, -ngl 99 -c 16384 q8_0 KV -np 2
- tau2: airline, 15 tasks, 1 trial, concurrency 2, max-steps 30, timeout 300, seed 42, temp 0.0 (agent)
- Window: 22:02-22:30 UTC; bonsai25-ptq1-v100 stopped, restored, verified (health ok, completion "Paris.")

## Result
reward = 0.3333, passes = 5/15, wall 1493 s, rc 0.
Terminations: user_stop 6, max_steps 6, empty_response 2, timeout 1.
Per-task: passes on tasks 1,3,6,9,13 (all user_stop); 11 also user_stop but scored 0.

## Comparison
| run | reward | passes | timeouts | sim placement | note |
|---|---|---|---|---|---|
| intake Nov 29 | 0.133 | 2/15 | 12 | 3060 CPU-mode | confounded — superseded by this rerun |
| rerun Nov 29 | 0.333 | 5/15 | 1 | V100 GPU | canonical-shape result |
Fleet rows: Bonsai-2.5 0.4667 / flashnext 0.20 / Inkling 0.133-0.1333 (this box, airline, seed 42).

## Verdict
The confound was real but not the whole story: GPU sim lifted 0.133 -> 0.333
(timeouts 12 -> 1), yet it still trails its own arch sibling Bonsai-2.5 (0.467)
and trails on LCB too (77.3 vs 85.3). Failure modes that remain are the model's:
6/15 max_steps (loop non-convergence) and 2 empty_response. GigaChat4-37B is
fast (97 t/s MTP-served) and 1M-ctx-capable, but does not beat Bonsai-2.5 as an
orchestrator candidate on any measured axis; keep it as a second-tier planner /
long-context retrieval specialist until a better agentic model appears.

Artifacts: /tmp/gigachat_rerun/{results.json,lane.log,server_gigachat.log,sim.log,sim3060_attempt.log};
sims: ~/git/tau2-bench/data/simulations/gigachat_rerun_1795989713/
lane script: ~/llm-benchmarks/scripts/gigachat_tau2_rerun_20261129.py
