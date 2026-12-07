# LoopedQwen WS6 — budget sweep: length effect vs. real quality

**Question:** is T=2's 1/5-vs-2/5 gap (and T=3's behaviour) real quality degradation from
extra loop passes, or only a length effect — extra passes spending more reasoning tokens
and hitting the same 2048 cap sooner?

**Answer in one line:** it is a length effect for T=1 and T=3 (identical pass sets at every
budget, T=3 slightly cheaper), but **T=2 is genuinely, specifically broken**: it never reaches
T=1 at any budget from 1024 to 4096, and forcing its LoopCD term off (`omega_t2 = 0.0`)
restores full parity at 3/5.

---

## 1. Method

| item | value |
|---|---|
| Harness | proven WS5 harness, unchanged: `lcb_runner.runner.main`, `release_latest`, first 5 problems, `--n 1 --temperature 0.0 --evaluate`, CWD = LCB repo (relative few-shot path) |
| Model | `bonsai-looped-f32.gguf` (shipped v3.1 adapter, arch `qwen35_looped`, loop.start 24 / loop.end 40 / count 4) |
| Server | `llama-server -ngl 999 -fa on -c 8192 --parallel 1 --temp 0 --jinja --reasoning-format deepseek`, `CUDA_VISIBLE_DEVICES=0` (V100) |
| Builds | socrates `47ceb2a21` (branch `ws1-mtp-map`), already built — **no rebuild, no src change** |
| Depths | `LLAMA_LOOPED_PASSES=1/2/3` |
| Budgets | `--max_tokens 4096 / 2048 / 1024` (9 runs) |
| Extra | one T=2 @ 4096 run with `--override-kv qwen35_looped.loop.think_omega_t2=float:0.0` |

Token accounting: `total_tokens` = server `completion_tokens`; `reasoning_tokens` =
exact, by tokenizing the returned `reasoning_content` through the server's own `/tokenize`
(a passive logging proxy sits in front of llama-server; the LCB harness is untouched).
No llama.cpp `statistics`/MTP acceptance is used anywhere.

**Knob verification (important — these knobs are silent in the default log):**

* Depth: median `tg` per run is a clean fingerprint — T=1 **61.8–62.4 t/s**, T=2
  **47.0–47.6 t/s**, T=3 **38.4–38.7 t/s**, at all three budgets (and the T=2/3 numbers match
  the WS5 runs, 47.3 / 38.7). `llama-cli -lv 5` directly prints `looped graph passes = 2`.
* Omega override: `llama-cli -lv 5` prints
  `override: Using metadata override (float) 'qwen35_looped.loop.think_omega_t2' = 0.000000`
  and the `build_loopcd_hidden ... omega=0.250000` line disappears (the `omega == 0`
  short-circuit). So the omega-run really had the contrastive term disabled.
* Greedy determinism confirmed: T=1/2048 reproduces the WS5 post-fix run token-for-token
  (863, 1278, 2048, 2048, 2048); the same problem at 1024/2048/4096 emits an identical
  prefix (863 tokens stays 863). Budget only truncates; it never changes the trajectory.

---

## 2. Budget sweep (per problem)

`P` = LCB grader pass, `F` = fail. Every `F` below has **code_len 0 and no closing fence** —
i.e. no run ever produced wrong code; it ran out of budget inside its reasoning.

### max_tokens = 4096

| T | 1873_A | 1873_B | 1873_D | 1883_B | 1883_C | pass | Σ tot tok | Σ reas tok |
|---|---|---|---|---|---|---|---|---|
| 1 | P 863 | P 1278 | **P 3773** | F 4096 | F 4096 | **3/5** | 14106 | 13554 |
| 2 | P 1080 | F 4096 | F 4096 | F 4096 | F 4096 | **1/5** | 17464 | 17297 |
| 3 | P 848 | P 1292 | **P 3198** | F 4096 | F 4096 | **3/5** | 13530 | 12995 |
| 2, ω=0 | P 1849 | P 1316 | P 3162 | F 4096 | F 4096 | **3/5** | 14519 | 13937 |

### max_tokens = 2048

| T | 1873_A | 1873_B | 1873_D | 1883_B | 1883_C | pass | Σ tot tok | Σ reas tok |
|---|---|---|---|---|---|---|---|---|
| 1 | P 863 | P 1278 | F 2048 | F 2048 | F 2048 | **2/5** | 8285 | 7941 |
| 2 | P 1080 | F 2048 | F 2048 | F 2048 | F 2048 | **1/5** | 9272 | 9105 |
| 3 | P 848 | P 1292 | F 2048 | F 2048 | F 2048 | **2/5** | 8284 | 7934 |

### max_tokens = 1024

| T | 1873_A | 1873_B | 1873_D | 1883_B | 1883_C | pass | Σ tot tok | Σ reas tok |
|---|---|---|---|---|---|---|---|---|
| 1 | P 863 | F 1024 | F 1024 | F 1024 | F 1024 | **1/5** | 4959 | 4797 |
| 2 | F 1024* | F 1024 | F 1024 | F 1024 | F 1024 | **0/5** | 5120 | 5009 |
| 3 | P 848 | F 1024 | F 1024 | F 1024 | F 1024 | **1/5** | 4944 | 4776 |

\* T=2 got 913 reasoning + 109 content tokens in on 1873_A — the only run in the whole sweep
that started writing code and was cut mid-block (fence `unterminated`), which is itself the
signature of T=2 arriving later to the code phase.

**Stop reason:** every non-pass row stopped with `finish_reason = length`; every pass row
stopped with `finish_reason = stop` after a closed fence.

**Pass set vs budget:** 1024 → 2048 → 4096 buys T=1 one extra problem (1873_D at 3773 tok)
and T=3 one extra problem (1873_D at 3198 tok), and buys **T=2 nothing** (still only 1873_A).
1883_B and 1883_C never close a fence at any depth or budget ≤ 4096 — they burn the entire
allowance in reasoning (`reasoning_tokens == total_tokens`, content 0). That is a
problem-difficulty ceiling of this adapter, not a depth effect: it is identical at T=1/2/3.

---

## 3. Length-matched view

For each **passing** solution — how much it thought vs. how much it wrote.

| problem | T | reasoning tok | content tok | total tok | extracted code (chars) |
|---|---|---|---|---|---|
| 1873_A | 1 | 701 | 159 | 863 | 453 |
| 1873_A | 2 | 913 | 164 | 1080 | 470 |
| 1873_A | 3 | 680 | 165 | 848 | 472 |
| 1873_A | 2 (ω=0) | 1633 | 213 | 1849 | 671 |
| 1873_B | 1 | 1096 | 179 | 1278 | 628 |
| 1873_B | 2 | — (never terminates ≤4096) | 0 | 4096 | 0 |
| 1873_B | 3 | 1110 | 179 | 1292 | 628 |
| 1873_B | 2 (ω=0) | 1133 | 180 | 1316 | 580 |
| 1873_D | 1 | 3565 | 205 | 3773 | 682 |
| 1873_D | 2 | — (never terminates ≤4096) | 0 | 4096 | 0 |
| 1873_D | 3 | 3013 | 182 | 3198 | 581 |
| 1873_D | 2 (ω=0) | 2979 | 180 | 3162 | 588 |

Read-out:

* **Coding output is depth-invariant.** The same problem yields essentially the same program at
  every working depth (1873_A: 453 / 470 / 472 chars; 1873_B: 628 / 628). Looping does not
  change *how well it codes*.
* **Looping changes how much it deliberates.** T=3 spends 3% fewer reasoning tokens than T=1 on
  1873_A (680 vs 701), 1% more on 1873_B (1110 vs 1096) and **15% fewer on 1873_D**
  (3013 vs 3565) — that is the budget that decides whether 1873_D passes at 4096.
* **T=2 is the outlier on the same axis**: it needs 30% more reasoning than T=1 for 1873_A
  (913 vs 701) and on 1873_B/1873_D it does not stop at all — it is still inside the reasoning
  block at 4096 tokens.

---

## 4. Verdict on the exit criterion

> At what token budget, if any, do T=2 and T=3 reach or beat T=1's pass count?

| budget | T=1 | T=2 | T=3 | T=2 vs T=1 | T=3 vs T=1 |
|---|---|---|---|---|---|
| 1024 | 1/5 | 0/5 | 1/5 | −1 (never reaches) | tie |
| 2048 | 2/5 | 1/5 | 2/5 | −1 (never reaches) | tie |
| 4096 | 3/5 | 1/5 | 3/5 | **−2 (gap widens)** | tie |

* **T=3 reaches T=1 at every budget tested** (1024, 2048, 4096) and beats it on efficiency
  (fewer reasoning tokens for the same pass set, 12995 vs 13554 total). It never beats T=1 on
  pass count. Extra passes out to T=3 are **quality-neutral** with the fixed mixer.
* **T=2 does not reach T=1 at any budget, at any tested budget from 1024 to 4096.** The gap is
  1 problem at 1024, 1 at 2048 and 2 at 4096 — it *widens* as the budget grows, because the
  extra budget converts into a pass for T=1 and into nothing for T=2. Reporting it plainly:
  **no budget in this range closes the T=2 gap.**
* Therefore the original "T=2 is 1/5 vs T=1's 2/5" was **not** a length artefact of the 2048 cap.
  Doubling the cap fully repairs T=1's missing problem (1873_D) and repairs nothing for T=2.
  The T=2 deficit is a property of the T=2 configuration, not of the budget.

**Ratchet down (1024):** T=1 falls to 1/5 and T=3 stays at 1/5 — so at the low end the two are
symmetric too, and no depth is "inherently better" in the sense of surviving a starved budget.
The asymmetry is entirely T=2.

### Why T=2 specifically — and the LoopCD follow-up (optional step 5)

With `omega_t2` forced to 0.0 at T=2 / 4096, T=2 goes **1/5 → 3/5** (A 1849, B 1316, D 3162),
i.e. exact parity with T=1 and T=3. Combined with the code path, the picture is:

* the extra pass itself is harmless (T=3 proves it), and T=2 with the contrastive term off is
  harmless too;
* the T=2 mixer uses `m_ref = m_0` (the *first* pass) with `omega = 0.25`, while T=3 uses
  `m_ref = m_penult` with `omega = 0.15`. Extrapolating 0.25×(last − first) is a far larger
  perturbation than 0.15×(last − penultimate), and it lands the model in a non-terminating
  reasoning loop on 1873_B/1873_D;

so, **post-fix, the contrastive term does not do its job at T=2 — it hurts**, and it is the sole
cause of the T=2 regression. Pre-fix the override "only changed when the broken trajectory
stopped"; now that the residual graph is correct, removing the term recovers 3/5, which means
the pre-fix result was masked by the broken mixer, not evidence that ω helps.

Suggested next probe (not run here, out of scope): sweep `omega_t2` over {0.0, 0.05, 0.10, 0.15}
and/or switch the T=2 reference to the penultimate pass, to see whether a milder T=2
extrapolation is *better* than ω=0 rather than merely non-harmful. Note ω=0 at T=2 costs reason
tokens on the easy problem (1849 vs 863 for 1873_A) even though it passes.

---

## 5. Caveats

* 5 problems, n=1, greedy. One-problem deltas are at the noise floor for general claims; what
  makes the *direction* reliable is that the decoder is deterministic — T=1/2048 reproduces the
  WS5 run exactly and each problem's trajectory is identical across budgets up to the cap.
* 1883_B / 1883_C are uninformative above 1024 tokens: every depth exhausts the budget in
  reasoning with zero content, so they only contribute "budget ceiling" rows, not quality signal.
* `-c 8192` caps the usable budget at ~7.3k (prompt ~0.6–0.8k); 4096 is the largest round budget
  that leaves headroom. Going beyond needs a larger context.
* V100 was shared with two co-tenant processes (~6.6 GB); no OOM, throughput stable across runs
  (61.8–62.4 / 47.0–47.6 / 38.4–38.7 t/s), so no contention signature in the data.

---

## 6. Artifacts

All on **socrates** (`/home/caimlas/llm-benchmarks/`):

* Raw CSV: `results/ws6-results.csv` (45 rows = 9 runs × 5 problems)
* Omega=0 CSV: `results/ws6-results-omega0.csv` (5 rows)
* Per-run logs: `results/ws6-<tag>-{server,lcb,proxy}.log`, `ws6-<tag>-proxy.jsonl`
  (proxy jsonl holds the full reasoning text + content per request)
* Matrix logs: `results/ws6-matrix.log`, `results/ws6-matrix-om0.log`
* Raw generations: `results/ws6-out/<tag>/Scenario.codegeneration_1_0.0{,_eval,_eval_all}.json`
* Scripts: `scripts/loopedqwen-ws6-matrix.sh`, `loopedqwen-ws6-analyze.py`,
  `loopedqwen-ws6-proxy.py` (proxy is a passive recorder only; the LCB harness is unmodified)

Nothing was deleted; every prior LCB output directory was moved aside to
`results/ws6-prevcopy-<tag>-<ts>`.
