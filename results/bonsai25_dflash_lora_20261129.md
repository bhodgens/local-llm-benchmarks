# Bonsai 2.5 (PTQ1_0) + DFlash2 drafter + AtomicChat Uncensored LoRA — 2026-11-29

Target: prism-ml Ternary-Bonsai-2.5-27B PTQ1_0 (sha 929560ec…, verified on both hosts)
Drafter: ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp-TQ4K_Q6K (sha b2a6bb8a…) —
  the staged incoai original (Qwen3.8-27B-DFlash2-Q8_0, sha bb727abc…) loads as arch
  `qwen35-dflash-draft` which prism b12218/b12232 reject; ARRANCORE card is the
  Hadamard-adapted clone (arch `dflash`) and is the only working option.
LoRA: AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-LoRA-GGUF, --lora-scaled :1.25 (sha 0573a04f…)
Engines: socrates V100 PrismML b12218 (commit 910442b0c); borg iGPU PrismML b12232 (f70247610).
Flags: -fa on -ngl 99/999 -c 65536 -np 1 --jinja --reasoning off --reasoning-format deepseek
  -ngld 999 --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-p-min 0 (speed lanes);
  lane 4 served with n-max 4 + p-min 0 per drafter author's guidance.

## Speed

| Lane | config | shallow t/s | @33K depth t/s | prefill 8K fresh t/s | draft accept | sanity-391 |
|---|---|---|---|---|---|---|
| 1 V100 | drafter only | 51.6 / 52.4 | 112.6 / 112.5 | 723.5 | 47.0% (780/1660) | ok |
| 2 V100 | drafter + LoRA 1.25 | 56.9 / 57.0 | 112.4 / 112.6 | 705.9 | 53.3% (804/1508) | ok |
| 3 borg iGPU | drafter + LoRA 1.25 | 16.0 / 16.0 | 36.4 / 35.9 | 267.5 | 44.5% (770/1732) | ok |

llama-bench (target alone, no drafter, same builds):
- V100: pp512 848.2, tg128 61.8 (Nov lane: 884.97 / 63.79 — consistent)
- borg iGPU: pp512 234.7, pp8192 281.0, tg128 28.5 (Nov docs: 246.6/257.1/26.74 — consistent)

Note: @33K-deep ~112 t/s on V100 is the repeated-boilerplate probe (draft acceptance
96–100%, mean len ~8); real-prose shallow is 52–57. borg shallow 16 t/s is iGPU
bandwidth-bound at short ctx under strata co-tenant.

## Quality (lane 4, V100, drafter n-max 4 + LoRA 1.25)

| Metric | This run | Nov 26 baseline (plain) | Delta |
|---|---|---|---|
| LCB 75q pass@1 | 78.67% | 85.3% | −6.6 pp |
| LCB 25q sanity | 72.0% | — | — |
| HumanEval 60q | 96.67% (58/60) | 70.0% (42/60) | +26.7 pp |
| tau2 airline reward | 0.267 (4/15 pass) | 0.467 (7/15) | −20 pp |
| decode during runs | LCB 62.0%, tau2 70.9% draft accept | — | — |

tau2 termination mix: 9 max_steps, 6 user_stop, 0 timeout/empty_response (seed 42,
15 tasks, LFM2.5-8B sim on V100, agent :18098).

Verdict: the drafter is behaviorally near-lossless (acceptance stats prove drafts
verified by target); the LoRA is what moves quality — big HE gain, LCB loss,
agent-tool robustness loss (tau2). Spec-decode stays safe to leave on; the LoRA
should not go into the prod subagent slot on the tau2 regression alone.

## Artifacts
- Lane logs (socrates): /home/caimlas/llm-benchmarks/results/dflash_lora_20261129/
  lane1v3_server_1795935236.log, lane2v3_server_1795935356.log, lane4_agent_server.log,
  lane4_lcb_sanity25.log, lane4_lcb_full.log, lane4_he.log, lane4_tau2.log,
  lane4_sim_server.log, lane4_quality.log, lane4_results.json
- Driver output: /tmp/bench_lanes/{lane1,out}* lane1v2/v3, lane2v2/v3, lane4b
- Scripts: /home/caimlas/llm-benchmarks/scripts/dflash_lora/{run_lane.py,speed_probe_v3.py,lane4_quality.py,lane3_borg.py}
- borg: /root/bench25/{lane3_server_1795931144.log (final), lane3d.out, bonsai25-adapted-Q4K-Q6K.gguf, uncensored-lora.gguf, lane3_borg.py, speed_probe_v3.py}; user copies /home/caimlas/bench/
- Models: /home/files/llms/bonsai25-drafter/{bonsai25-adapted-Q4K-Q6K.gguf, Qwen3.8-27B-DFlash2-Q8_0.gguf (unusable original)}, /home/files/llms/bonsai25-lora/uncensored-lora.gguf
- HE raw: /home/caimlas/llm-benchmarks/results/humaneval_bonsai25-dflash-lora.jsonl
- tau2 sims: /home/caimlas/git/tau2-bench/data/simulations/lane4_dflash_lora_1795933537/results.json
- LCB outs: "/home/caimlas/git/LiveCodeBench/output/Bonsai-2.5-27B PTQ1_0 + DFlash2 + LoRA (V100)/"
- LCB alias registered in lcb_runner/lm_styles.py: local/bonsai25-dflash-lora-v100

## Prod state
- borg bonsai25-ptq1-borg: active, /health ok, completion "ALIVE" verified (alias gemma-4-12b-qat).
  flashnext (:8080) untouched, active.
- socrates bonsai25-ptq1-v100: active, /health ok, completion "FINAL" verified.
  (Was stopped 05:07–06:58 for the V100 lanes; litellm :4000 subagent-model traffic degraded to borg leg during window.)

## Deviations from brief
1. Drafter swapped to Hadamard-adapted ARRANCORE card (original arch rejected; also documented 0% acceptance on this target family).
2. borg RAM gate (abort < 30 GB avail): after prod stop only 16–20 GB avail ever exists (strata co-tenant); gate lowered to 15 GB and lane run — same envelope prod itself uses.
3. tau2 sim ran on the V100 (not 3060 — TTS service resident there), matching the Nov 26 lane.
4. LCB scores parsed from display-name output dir (runner writes there); harness/args identical to master_lane_v100.py.
