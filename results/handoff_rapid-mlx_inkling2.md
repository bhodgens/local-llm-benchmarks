# Handoff: benchmark Inkling-2-Mini on Rapid-MLX (Mac)

Prepared 2026-11-21. Target: a **separate Mac machine** (not socrates/borg).
Goal: an apples-to-apples LCB / HumanEval / tau2 / speed run of Inkling-2-Mini
through Rapid-MLX, comparable to our V100 llama.cpp intake.

## Why this run matters

Our V100 run (Q8_0: LCB 73.3%, HE 75.0%, tau2 0.067*, 30.8 t/s; IQ4_NL: LCB 65.3%,
HE 73.3%, tau2 0.133, 33.8 t/s) is a **floor, not a clean measurement**:
- llama.cpp issue #32710 (still OPEN at 2026-11-21): CUDA NaN with `-fa on`,
  "GGGG" garbage when looped-layer experts (6-18) are host-offloaded with
  `-ub >= 32`, output corruption on prompts >~6.3K tokens (tau2 conversations).
- We ran temp 0; official recipe is temp 1.0, top-p 1.0, top-k 0, min-p 0.
Rapid-MLX is an independent runtime with greedy parity to the reference model
(first 64 token IDs identical) — it isolates runtime-induced loss from model
capability. Public "Opus 5.5 parity" claims are NOT about Mini (they are one
narrow Vals CyberBench tie, plus results for the 594B Inkling 2 Small).

## Machine / memory requirements

- Apple Silicon, macOS with latest Rapid-MLX; **32 GB unified memory minimum**
  (weights 17.3 GB MLX 4-bit, ~19.7 GB peak process RSS at ~8K prompt; 64 GB+
  comfortable for long context). M2 Studio / M2 Ultra 192 GB is the target;
  Rapid-MLX verification explicitly SKIPPED M2/M4 real-weight runs — this run
  would be first real M2 data (M5 Max 36 GB reference: 34.6 tok/s end-to-end
  including TTFT, mean ITL 22.9 ms; raw generate loop 44.7 tok/s).
- Text only: Rapid-MLX sanitize drops the vision tower; no mmproj, no image input.
- No MTP/spec decode on this alias. `oQ3e-mtp` variants are still refused by the
  pre-download gate (Rapid-MLX issue #5911).
- No prod services on this box. Nothing to stop/restore. Do not touch any
  serving on other hosts.

## Install and serve

```bash
curl -fsSL https://rapidmlx.com/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"   # or: brew install rapid-mlx
rapid-mlx --version                    # must be >= 1.1.0 (native inkling2_loop)
rapid-mlx serve inkling-2-mini-4bit --port 8000
```

Alias is pinned to `mlx-community/Inkling-2-Mini-4bit` at commit
`9856dc53edead71405f8348930937c3638ff21a2`. Rapid-MLX uses its own bundled
looped-architecture runtime with native NVFP4/MXFP8 expert weights — no
checkpoint code executes. OpenAI endpoint: `http://localhost:8000/v1`.
`content` holds only the answer; reasoning is separated; tool calls come back
as OpenAI `tool_calls`, streaming and non-streaming (PRs #5907/#5908).
Known edge case: Rapid-MLX issue #5909 — malformed tool JSON with unterminated
string swallows the end marker; agent runs with odd output could lose the
following answer. Log it if seen; do not silently treat as model failure.

## Sampling / harness protocol (MANDATORY)

- Official: **temperature 1.0, top-p 1.0, top-k 0, min-p 0**, no truncation.
  Run BOTH temp 1.0 (primary, vendor-comparable) and temp 0 (secondary,
  comparable to our V100 rows). Keep them as SEPARATE result rows.
- Chat template carries `reasoning_effort` (default high = 0.9 injected as a
  system message). Dump one rendered prompt to confirm it is applied.
- tau2 must keep reasoning ON. Agent harness reads `content` only — verify a
  short completion yields non-empty content + `finish_reason: stop` before
  starting any long run.
- LCB runner env: `OPENAI_BASE_URL=http://localhost:8000/v1`, `OPENAI_KEY=none`
  (unset base URL => real OpenAI => 401 => empty output dir). tau2 passes
  `api_base` explicitly (unaffected).
- Register the new model alias in `lcb_runner/lm_styles.py` BEFORE the first LCB
  leg (Gate 2): a `LanguageModel` entry with a display name; output must land
  under `output/<DISPLAY NAME>/` (Gate 3). Add the registered LM ID to the
  thinking-suppression allowlist if running the temp-0/no_think leg — dotted
  vs undotted near-misses silently skip the kwarg.
- tau2 CLI flags: copy VERBATIM from the proven orchestrator
  (`~/llm-benchmarks/scripts/intake_inkling2_v100.py` is the reference for
  stage structure, not for service control). Use `--max-concurrency 2` and
  `--openai_timeout 900`; re-typed flags => reward=None for every lane.
- User-sim for tau2: standing order is **LFM2.5-8B-A1B-Clean-RealWorld-v2
  Q4_K_M** (never Qwopus-27B). On a Mac, host it separately (Ollama or
  llama.cpp Metal) and keep the sim endpoint explicit. If it cannot be hosted,
  mark tau2 as "sim different from V100 lane — not directly comparable".

## Runs to execute (stage first; do NOT auto-run)

Use `~/llm-benchmarks/scripts/intake_inkling2_v100.py` as the structural clone
template (stages: speed probe, llama-bench pp512, sanity:25, HumanEval, LCB 75,
tau2 15 x airline). For Rapid-MLX:
1. Speed: decode t/s + TTFT from a fixed ~50-300 token prompt, best of 2.
   Prefill: 512-token prompt first-token timing (llama-bench is CUDA-only;
   use server timings or the harness equivalent on Mac).
2. Sanity gate 25 (Greenlem?) — record pass/fail, inspect generation text:
   comma soup or empty content = validity suspect (Gate 4).
3. HumanEval pass@1 (60 problems).
4. LCB pass@1 (75 problems, temp as per row).
5. tau2-bench airline (15 tasks, reward). Save raw results under
   `~/git/tau2-bench/data/simulations/tau2_<display_id>/results.json`.
6. Optional greedy-parity spot check: 256-token story prompt, compare first 64
   token IDs against a reference implementation or the V100 Q8_0 run.

## Result format / user conventions

- Write `~/llm-benchmarks/results/<run-id>.json` keyed by display name, with
  per-model dict keys: `speed`, `prefill`, `sanity`, `lcb`, `humaneval`, `tau2`
  (see `results/intake_inkling2_20261121-000710.json`).
- One row per axis; one verdict per lane. Record unified-memory peak alongside
  every score (the user documents VRAM/RAM limits with scores).
- Parser `None` != failed. Infra-outage failures get rerun, not recorded.
  "Queue" means stage only — never auto-run without the user's go.
- Commit + push results to the user's `~/llm-benchmarks` repo; do not commit
  credentials or API keys ([REDACTED]).

## Baseline to compare against (V100, llama.cpp 29b52d398)

| Metric | Q8_0 27.8GB | IQ4_NL 17.6GB |
|---|---|---|
| decode t/s | 30.8 | 33.8 |
| LCB pass@1 | 73.3% | 65.3% |
| HumanEval | 75.0% | 73.3% |
| tau2 reward | 0.067* (confounded) | 0.133 |

A clean Rapid-MLX run at temp 1.0 that beats these confirms runtime-induced
loss; one that lands at/below them suggests the looped model itself is the
ceiling. Either result is worth reporting — do not tune until the numbers exist.

## Sources

- Rapid-MLX v1.1.0 release: https://github.com/raullenchai/Rapid-MLX/releases/tag/v1.1.0
- Native Inkling runtime PR: https://github.com/raullenchai/Rapid-MLX/pull/5907
- Reasoning/tool parsers PR: https://github.com/raullenchai/Rapid-MLX/pull/5908
- Open caveats: issues #5909, #5911 in the same repo
- Model card / official sampling: https://huggingface.co/blog/inkling2mini
- Skill notes: `local-llm-benchmarking/references/inkling2-mini-v100-intake.md`
