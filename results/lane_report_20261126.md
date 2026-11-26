# V100 Multi-Model Lane Report — 2026-11-25/26

Models: Ling-3.2-air IQ1_S, Bonsai-2.5-27B PTQ1_0, SenseNova-Loop-9B Q4_K_M, Inkling-2-Mini Q8 (NInfer engine).
Hardware: Tesla V100 32GB (sm_70) only. RTX 3060 untouched. gemma-4-12b-qat prod stopped for the measurement windows and restored after each (3 windows total).

## Engines (all built with explicit arch flags, cubins verified)

| Engine | Build | Arch verification |
|---|---|---|
| llama.cpp upstream `d35dc4d9e` (12676) | `/var/tmp/llms/ling32/llama-src/build-v100` | `-DCMAKE_CUDA_ARCHITECTURES=70` |
| PrismML llama.cpp `910442b` (12218) | `~/git/llama.cpp-prismml-b25/build-v100` | cuobjdump: 243 sm_70 + 243 sm_86 cubins |
| OpenSenseNova llama.cpp `24ea7bb78` | `~/git/llama.cpp-sensenova/build-v100` | cuobjdump: 149 sm_70 + 149 sm_86 |
| NInfer 0.19.0 | `~/ninfer-3090/build-v100` | sm_70 build, BUILD_RC=0 |

PrismML HEAD chosen over b12178 prebuilt per the perf/stability criterion: PTQ1_0 MMQ block-scale fix (#411) and GQA-6 FA prefill fix (#410) apply unconditionally to sm_70/sm_86; Hopper/Metal/Arc gains in the same window are arch-gated and irrelevant here. b12178 kept as DR fallback, not benched.

## Results

| Model | LCB 75q | HE 60q | tau2 airline | tg128 | pp512 | pp8192 |
|---|---|---|---|---|---|---|
| Ling-3.2-air IQ1_S (124B.A5.1B, 27.75 GiB, fully resident) | 0.2933 | 0.800 | 0.1333 | 66.08 | 1043.9 | 685.1 |
| Bonsai-2.5-27B PTQ1_0 (26.9B, 5.57 GiB) | **0.8533** | 0.700 | **0.4667** | 63.79 | 885.0 | 821.7 |
| SenseNova-Loop-9B Q4_K_M (5.41 GiB) | 0.440 | **0.9167** | 0.0667 | 9.42 | 1078.8 | 974.0 |
| Inkling-2-Mini Q8 via NInfer | 0.72 (25q sanity) | — | — | **84.4** | — | — |
| Inkling-2-Mini Q8 via NInfer + DSpark | — | — | — | 86.3 (+2%) | — | greedy byte-equality gate: PASS |

Reference (from prior sessions): Inkling Q8 upstream llama.cpp 30.8 t/s, IQ4_NL 33.8; carl0sfelipe inkling2-speed fork: Q8 48.2, IQ4_NL 56.2 (+57/+66%). Community top: ~200-220 t/s (4090, vLLM FP8+drafter); 155-158 t/s (R9700 spec-decode/patched builds).

## Verdicts

- **Bonsai 2.5 PTQ1_0 is the standout**: best LCB (85.3%) and best tau2 (0.467) of the session at 63.8 t/s decode — 27B-class quality from a 5.6 GiB ternary file. The MTP draft leg did not run (see notes); PTQ1_0-alone is already the practical config.
- **SenseNova-Loop-9B**: 91.7% HE at 9B is excellent, but the looped recurrence costs decode (9.4 t/s; 32 stored layers run as 56) and long-context agent work collapses (tau2 0.067 — slow decode balloons turn time). Prefill (1079/974) is fine. Verdict: great on paper for one-shot code tasks, painful for interactive/agent use on V100.
- **Ling-3.2-air IQ1_S**: 1.56 bpw of a 124B MoE fully resident at 66 t/s decode is the headline; quality is weak everywhere (LCB 29.3%, tau2 0.133). IQ1_S quant loss is likely a factor (IQ2_XXS didn't fit with prod co-resident; separate session).
- **NInfer on Inkling**: 84.4 t/s vs upstream llama.cpp 30.8 on identical weights — 2.7x. DSpark adds little on this artifact (86.3, +2%) but passes the greedy byte-equality gate, so it is safe to leave on. Best V100 Inkling number recorded to date.

## Process notes / incidents (all fixed)

1. Background download loops kept dying silently (turn-end reclamation + pgrep self-match false positive). Fix: detached `hf download` via `systemd-run --user` units (survive session), sizes byte-verified against HF API.
2. `/` filled to 100% mid-lane (apt cache + staging). Fix: apt clean, IQ2_XXS (35 GB, already measured) and Q2_0 (redundant) removed; big files relocated to `/home/files/llms`. Ling IQ2_XXS GGUF deleted after its numbers were captured in LING32_V100_BENCH.md.
3. PrismML build: fork renamed UI options; `LLAMA_SERVER_WEBUI=OFF` ignored; failed HF asset fetch left a partial `dist/` that hard-fatal-errored validation even with UI off. Fix: `LLAMA_USE_PREBUILT_UI=OFF` + `LLAMA_BUILD_UI=OFF` + delete partial dist.
4. SenseNova build: stale `/usr/bin/nvcc` (12.0) hijacked CMake identification. Fix: explicit `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`.
5. tau2 from systemd units: `uv` not on unit PATH (`~/.local/bin`). Fix: absolute uv path.
6. NInfer serve: artifact is a positional arg (not `--model`), requests must use the advertised model id (`--model-id inkling2`), and LCB's runner sends `model = model_name` — solved by registering the LCB alias with model_name `inkling2`.
7. Sidecar race: speed_rerun loaded results.json at launch and clobbered concurrent writers' keys on its final write. Lesson: multi-writer sidecars need read-merge-write at save time (fix_sidecar.py repaired the lost ling tau2 key from the authoritative log).
8. Ingest mapping: ninfer speed rows nest under `plain`/`dspark`, not the `speed` list; legacy `error` keys from aborted legs must not mark rows `failed` when repair runs filled the scores.
9. Report correctness gate used before commit: rows parsed out of report.html DETAIL_DATA and checked for gpu label, status, throughput, and all three benchmark scores.

## Artifacts

- Sidecar: `/tmp/bench_lanes/results.json` — logs: `/tmp/bench_lanes/{master_lane,repair,speed_rerun,ninfer_rerun,ninfer_lcb}.log`
- HE raw: `results/humaneval_{ling32-iq1s,bonsai25-ptq1,sensenova-loop9b}.jsonl`
- Lane scripts archived: `scripts/master_lane_v100.py`, `scripts/repair_lane_v100.py`, `scripts/ingest_lane_results_v100.py`
- progress.json (both copies) + report.html regenerated; prior orphaned Inkling intake rows folded in as `[intake]` rows with fork-speed fields.
