# Looped CUDA Quality Spot Check — LCB 5-Problem x T=1/2/3 (V100)

- **Date:** 2026-12-01 (UTC)
- **Host:** socrates, GPU0 Tesla V100-class (GV100GL, sm_70), `-ngl 999`, `CUDA_VISIBLE_DEVICES=0`
- **Build:** bhodgens-llama.cpp build-cuda 0.7.0-dev (b12275-dc850d71e), llama-server
- **Model:** `~/models/bonsai-looped-f32.gguf` (arch `qwen35_looped`, PTQ1_0 ternary, T_max cap 3)
- **Knob:** `LLAMA_LOOPED_PASSES=$T`; server flags `--jinja --reasoning-format deepseek -c 16384 --temp 0`
- **Harness:** house `lcb_runner` (`~/git/LiveCodeBench`, OpenAI backend, `local/bonsai25-ptq1-v100` alias), scenario codegeneration, `--release_version release_latest --num_problems 5 -n 1 --temperature 0.0 --max_tokens 2048 --evaluate`. Prompt = LCB generic zero-shot template (same for all 15 runs). Greedy.
- **Problems (release_latest, first 5 by qid sort):** 1873_A A. Short Sort, 1873_B B. Good Kid, 1873_D D. 1D Eraser, 1883_B B. Chemistry, 1883_C C. Raspberries (all Codeforces easy)
- **Runner script:** `~/llm-benchmarks/scripts/lcb_spotcheck_looped_v3.sh`; per-T raw outputs kept in `~/llm-benchmarks/results/looped-cuda-quality-logs/per-T-output/T{1,2,3}`

## Results table (per problem x per T)

| Problem | T=1 | T=2 | T=3 |
|---|---|---|---|
| 1873_A A. Short Sort | PASS | fail (-4) | fail (-4) |
| 1873_B B. Good Kid | PASS | fail (-4) | fail (-4) |
| 1873_D D. 1D Eraser | fail (-4) | fail (-4) | fail (-4) |
| 1883_B B. Chemistry | fail (-4) | fail (-4) | fail (-4) |
| 1883_C C. Raspberries | fail (-4) | fail (-4) | fail (-4) |
| **TOTAL** | **2/5** | **0/5** | **0/5** |

## Generation stats

Per-problem generated (completion) tokens, server `print_timing`:

| Problem | T=1 gen tok | T=2 gen tok | T=3 gen tok |
|---|---|---|---|
| 1873_A | 863 | 42 | 2048 |
| 1873_B | 1278 | 20 | 2048 |
| 1873_D | 2048 | 12 | 2048 |
| 1883_B | 2048 | 4 | 2048 |
| 1883_C | 2048 | 15 | 2048 |
| **total (5 problems)** | **8285** | **93** | **10240** |

Mean decode t/s across all requests: T=1 ~62, T=2 ~46 (short windows), T=3 ~38.

### Thinking-token verdict

**The expected 'looping reduces thinking tokens' signal did NOT materialize.** The opposite was observed on this fixture:

- T=1: 2 of 5 problems produced clean code blocks within budget (863 and 1278 tok); the other 3 burned the full 2048-token budget in thinking ramble without closing the code fence (hence err -4, empty extract).
- T=2: every problem emitted only 4-42 tokens and hit EOS inside the thinking phase, producing degenerate tail text (e.g. `10000[00000[0300[[0...`) - 0 usable code. Total gen tokens collapsed to 93.
- T=3: every problem burned the full 2048-token budget in degenerate digit-stream thinking (e.g. `0000000000,10,00000,...`), never closing a fence. Total 10240 tokens wasted, no usable code.

Raw llama-cli cross-check (no server layer): T=1 emits coherent reasoning; T=2 emits `Vv[[` then EOS; T=3 emits an endless digit stream. Confirms the failure is the looped model's greedy behavior at T>1, not a harness artifact.

## Discovered issues

1. **[Harness] v1/v2 matrix runs shared one output dir** (`output/Bonsai-2.5-27B PTQ1_0 (V100)` keyed by the lm_styles model_repr, not by model file), so each T overwrote the previous T's results. v3 copies each T's output to `per-T-output/T$n` before the next run. Any future looped-vs-stock LCB run must use distinct `LanguageModel` entries per T or copy out per T.
2. **[Harness] v1 (no `--jinja --reasoning-format deepseek`) returned empty `message.content` for every request** - the chat template emits `[Start thinking]` and without reasoning extraction the raw think+code text confused the fence extractor; v1 scored 0.4/0.0/0.0 partly on empty extraction. All v1/v2 numbers are superseded by v3.
3. **[Quality] T>1 greedy is unusable for code generation on this checkpoint**: T=2 collapses to instant-EOS degenerate output (~4-42 tokens), T=3 to infinite digit-ramble that burns the whole token budget. This is consistent with the earlier smoke finding (degenerate greedy output at T=2/3 on the tiny fixture) and extends it to real prompts: un-retrained loop reuse degrades, not improves, and the reference-data expectation of '+2pp at T=2 raw looping' is NOT reproduced here.
4. **[Token efficiency] The hypothesized thinking-token reduction from looping is inverted at T>1**: T=2 emits almost no tokens (EOS collapse) and T=3 emits maximal ramble. Neither is a usable reasoning-efficiency win.
5. **[Harness] The first-5-by-qid selection is 5 easy Codeforces problems from one contest window** - fine for a smoke, weak for a verdict. A later full run should spread the sample across contest dates/difficulties.

## Caveats

- n=5, all easy, single seed (greedy): this is a directional smoke, not a pass@1 estimate. Confidence interval on 0/5 vs 2/5 at n=5 is huge.
- LoopCD is not implemented in this port; this measures raw loop depth only.
- T=1 here is the looped checkpoint at depth 1 (verified earlier byte-identical to stock), so 2/5 is effectively the stock quality baseline for this model/harness combo.
- The three T=1 failures were budget exhaustion (2048 max_tokens), not wrong code; a bigger budget might pass some. Fixed at 2048 for all T per the leaf.

