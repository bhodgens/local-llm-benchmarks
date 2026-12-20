# local-llm-benchmarks

Local inference benchmarks of key open-weight models for local coding and
agentic use, run on commodity GPUs rather than cloud cards.

Primary target hosts and GPUs:

- NVIDIA RTX 3060 12GB (default lane)
- AMD Radeon AI PRO R9700 32GB + Ryzen AI MAX+ 395 (Strix Halo) - the **borg** lane
- V100 32GB lanes (cuda:0), 3060/V100 swaps

## What this repo measures

Models are scored on coding and agentic work with:

- HumanEval
- LiveCodeBench
- tau2
- decode tokens/sec
- failure capture

Every metric is recorded per model name, quant (Q4_K_M etc.), and GPU in one
machine-readable file, `final_results.json`, so verdicts are comparable across
runs, not eyeballed from logs.

## Where the important data lives

| Path | What it is |
|---|---|
| `final_results.json` | Canonical scored results table (model, category, human_eval, livecodebench, tau2, decode_tps, gpu) |
| `bench_results.json` | Raw per-run benchmark output |
| `bench_cfg_results.json` | Config-to-result mapping |
| `progress.json` | Queue / run progress state |
| `QUEUE.md` | Models queued or blocked (with BLOCKER notes per model) |
| `QUEUE-bonsai2-perf.md` | Perf-lane queue for the bonsai2 family |
| `BORG_RESULTS.md` | Reference borg lane run (R9700 + Strix Halo, ROCm 7.2.1), dated |
| `results/` | Per-campaign artifacts, charts, sweep JSON, dated markdown summaries |
| `benchmarks/` | Raw per-host, per-date benchmark captures (e.g. `borg-2026-10`, `v100-2026-10`) |
| `capture/` | Generation / perf output captures for comparison runs |
| `data/` | Input datasets (e.g. `lcb_medium40.jsonl`) |
| `scripts/` | Benchmark runners (`bench_*.py`), lane scripts (`borg/`), host build scripts |

## The borg lane

Big-model / multi-device work runs on **borg** (R9700 32GB GDDR6, gfx1201) plus
the Strix Halo APU (124GB unified, gfx1151) over ROCm 7.2.1. Results and gate
notes for that host are in `BORG_RESULTS.md`; the runner is
`scripts/bench_borg_lanes.py`. See `results/bonsai2*` and `results/bonsai25*`
for recent borg-led sweep and depth campaigns.

## Contributing a run

Add raw output under `benchmarks/<host>-<YYYY-MM>/`, ensure the run is captured
into `bench_results.json`, then regenerate `final_results.json` with
`scripts/generate_report.py`.

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)
